// RX connection of the LSP receiver, one per peer: parses its frames, fills the stream rings and reports CTRL status.
#ifndef LSP_RECEIVER_PARSE_BEAT_HPP
#define LSP_RECEIVER_PARSE_BEAT_HPP

#include "common.hpp"
#include "constants.hpp"
#include "controller_tx.hpp"
#include "helpers.hpp"
#include "utils.hpp"
#include "ring_buffer.hpp"
#include <cerrno>

namespace lsp {
    namespace receiver {
        using namespace messages;
        using namespace helpers;
        using namespace constants;
        using namespace utils;
        using namespace ring_buffer;
        using namespace receiver;

        // Parser state, kept across beats
        enum class connection_state : unsigned char {
            EXPECT_FRAME_START,
            EXPECT_BEAT,
            DISCARDING_INVALID_FRAME,
        };

        struct decoded_beat_t {
            // Declares whether the beat was constructed from new data by read_nb on the wire.
            bool valid;

            /** Hypotheticals */

            // For every chunk: if this were a header, where would the next header be? (segment.chunks)
            ap_uint<clog2(1 + CHUNKS_PER_BEAT)> nextHeaderStart[CHUNKS_PER_BEAT];

            // Mask that tells the payload chunks, assuming that the given chunk is a header
            ap_uint<CHUNKS_PER_BEAT> payloadValidMask[CHUNKS_PER_BEAT];

            // Mask telling whether, if the given chunk would be a header, it would be BLOCKED
            ap_uint<CHUNKS_PER_BEAT> blockedValid;

            // For every chunk: if this were a header, what stream ID would this data segment belong to
            static constexpr int StreamIDWidth = decltype(data_segment_t<MAX_SEGMENT_PAYLOAD_WIDTH>::stream)::width;
            ap_uint<StreamIDWidth> streamIDs[CHUNKS_PER_BEAT];

            /* Data */

            // LSP header
            ap_uint<1> hasFrameHeader;
            ap_uint<FRAME_TYPE_WIDTH> frameType;
            ap_uint<FSN_WIDTH> fsn;

            // Derived from the global frameChunksLeft counter
            // On Beat 0: beat writes it, caller reads it from the struct
            // Beat 1...: caller passes it, beat constructs mask from it
            ap_uint<PAYLOADCHUNKS_WIDTH> payloadChunks;
            ap_uint<CHUNKS_PER_BEAT> chunkMasked;
            ap_uint<PAYLOADCHUNKS_WIDTH> chunksLeftAfter;

            // Beat information
            ap_uint<BEAT_WIDTH> data;
            ap_uint<1> last;
            ap_uint<1> user; // = bad FCS

            // Where do we start the walk of headers
            ap_uint<clog2(1 + CHUNKS_PER_BEAT)> start;


            // Given a beat from wire, decode it by  creating masks and offsets for all possible
            // header positions. Actual masking on which chunks are layers is done afterwards.
            template<ethertype_or_tag Tag>
            static decoded_beat_t decode(
                const beat_t &beat,
                const bool valid,
                const bool previousBeatWasLastInFrame,
                const ap_uint<FRAME_TYPE_WIDTH> &frameType,
                const ap_uint<PAYLOADCHUNKS_WIDTH> &frameChunksLeft
            ) {
                #pragma HLS inline
                decoded_beat_t decoded;
                decoded.valid = valid;
                decoded.last = beat.last;
                decoded.data = beat.data;
                decoded.user = beat.user;

                // Decide if we need to decode the LSP header now
                if (previousBeatWasLastInFrame) {
                    // Find offset
                    static constexpr int HeaderOffset = getOffsetFromEthertype(Tag);
                    decoded.start = HeaderOffset / CHUNK_SIZE_BITS + 1;
                    decoded.hasFrameHeader = 1;
                    header_t header = header_t::unpack(beat.data >> HeaderOffset);
                    decoded.fsn = header.frameSequenceNumber;
                    decoded.frameType = header.frameType;
                    decoded.payloadChunks = header.payloadChunks;
                } else {
                    decoded.payloadChunks = frameChunksLeft;
                    decoded.frameType = frameType;
                    decoded.hasFrameHeader = 0;
                    decoded.start = 0;
                }

                // How many chunks can at most be valid in this beat
                auto chunksInBeat = CHUNKS_PER_BEAT - decoded.start;
                auto chunksLeftHere =
                    (decoded.payloadChunks >= chunksInBeat)
                    ? ap_uint<PAYLOADCHUNKS_WIDTH>(chunksInBeat)
                    : decoded.payloadChunks;

                // Mask off invalid chunks
                decoded.chunkMasked = makeMask<CHUNKS_PER_BEAT>(chunksLeftHere, decoded.start);

                // This will be read by the caller
                decoded.chunksLeftAfter =
                    (decoded.payloadChunks >= chunksInBeat)
                    ? ap_uint<PAYLOADCHUNKS_WIDTH>(decoded.payloadChunks - chunksInBeat)
                    : ap_uint<PAYLOADCHUNKS_WIDTH>(0);

                // Get next header pos
                for (int i = 0; i < CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    data_segment_t<MAX_SEGMENT_PAYLOAD_WIDTH> segment
                        = data_segment_t<MAX_SEGMENT_PAYLOAD_WIDTH>::unpack(beat.data >> (i * CHUNK_SIZE_BITS));
                    // Clamp malformed or invalid headers
                    if (segment.chunks + i >= CHUNKS_PER_BEAT) {
                        segment.chunks = CHUNKS_PER_BEAT - 1 - i;
                    }
                    decoded.nextHeaderStart[i] = (i + 1 + segment.chunks);
                    // A filler is no BLOCKED report, so that it triggers no ACK
                    decoded.blockedValid[i] = segment.chunks == 0 && segment.stream != FILLER_STREAM_ID;
                    decoded.payloadValidMask[i] = makeMask<CHUNKS_PER_BEAT>(segment.chunks, i+1);
                    decoded.streamIDs[i] = segment.stream;
                }
                return decoded;
            }
        };


        /*
        Follows up on a decoded_beat_t. It receives one and walks the indices of the headers
        to find out which of the supplied potential headers are actual headers. This can be used to create
        segments which are then consumed later down the pipeline by, for example, the ring buffer.
        */
        template<int Streams>
        struct walked_beat_t {
            bool isBlocked[Streams];
            ap_uint<1> anyBlocked = 0;

            // Per Stream: Valid data chunks. Created from several masks:
            // - chunksValidMask from decode-stage (dont consider chunks outside the frame)
            // - is a valid chunk because it lies in an area of a valid header
            // This is later passed to the ring buffer
            ap_uint<CHUNKS_PER_BEAT> isValidData[Streams];

            // kept from decode stage
            bool valid;
            ap_uint<1> last;
            ap_uint<1> user;
            ap_uint<1> hasFrameHeader;
            ap_uint<FSN_WIDTH> fsn;
            ap_uint<FRAME_TYPE_WIDTH> frameType;

            // Here this means the _remaining_ chunks, since every beat when decoding
            // receives its own value for this. This does NOT refer to the frame payloadChunks.
            ap_uint<PAYLOADCHUNKS_WIDTH> payloadChunks;

            // The beat's data, for the gather next to the commit
            ap_uint<BEAT_WIDTH> data;

            /*
            Receive a decoded beat, walk its indices and ready it for the commit stage, returning a walked beat.
            */
            static walked_beat_t<Streams> walk(const decoded_beat_t &beat) {
                #pragma HLS inline
                walked_beat_t<Streams> walked;
                walked.valid = beat.valid;
                walked.last = beat.last;
                walked.user = beat.user;
                walked.fsn = beat.fsn;
                walked.frameType = beat.frameType;
                walked.hasFrameHeader = beat.hasFrameHeader;
                walked.payloadChunks = beat.payloadChunks;
                walked.data = beat.data;

                // Walk headers. We know the offset of the first valid header. Go from here
                ap_uint<CHUNKS_PER_BEAT> validHeaders = 0;
                ap_uint<clog2(1 + CHUNKS_PER_BEAT)> lastValidHeader = beat.start;
                for (int i = 0; i < CHUNKS_PER_BEAT; i++) {
                    // Need unroll here to maintain II=1. Without unrolling
                    // there is a pipeline, but it can only ingest 1 chunk at a time, so II=8 would
                    // be the result.
                    #pragma HLS unroll
                    if (lastValidHeader < CHUNKS_PER_BEAT) {
                        validHeaders[lastValidHeader] = 1;
                        lastValidHeader = beat.nextHeaderStart[lastValidHeader];
                    }
                }
                validHeaders &= beat.chunkMasked;

                // Mask valid data and calculate blocked entries
                for (int stream = 0; stream < Streams; stream++) {
                    #pragma HLS unroll
                    walked.isBlocked[stream] = false;

                    // Cut off chunks from beyond the frame
                    ap_uint<CHUNKS_PER_BEAT> payload = 0;
                    for (int i = 0; i < CHUNKS_PER_BEAT; i++) {
                        #pragma HLS unroll
                        if (validHeaders[i] && beat.streamIDs[i] == stream) {
                            // if the segment is BLOCKED, store it here for the stream
                            walked.isBlocked[stream] |= beat.blockedValid[i];

                            // Build the DATA payload
                            if (!beat.blockedValid[i]) {
                                payload |= beat.payloadValidMask[i];
                            }
                        }
                    }
                    walked.isValidData[stream] = payload & beat.chunkMasked;
                }

                // Reduce if any streams are blocked. this also counts unknown stream IDs:
                // In doubt just send an ACK - even if the stream ID is wrong this might free
                // space for the sender.
                walked.anyBlocked = (validHeaders & beat.blockedValid) != 0;

                return walked;
            }
        };

        /** Gather each stream's payload chunks of a beat to the front (bank offset 0), so that the ring
        write only rotates them by its bank pointer. Per stream: the gathered chunks, the banks to write
        (the first counts[s] ones) and the number of payload chunks. */
        template<int Streams>
        void gatherDataSegments(
            const ap_uint<BEAT_WIDTH> &data,
            const ap_uint<CHUNKS_PER_BEAT> (&isValidData)[Streams],
            ap_uint<CHUNK_SIZE_BITS> (&chunks)[Streams][CHUNKS_PER_BEAT],
            ap_uint<CHUNKS_PER_BEAT> (&writeEnables)[Streams],
            ap_uint<clog2(1 + CHUNKS_PER_BEAT)> (&counts)[Streams]
        ) {
            #pragma HLS inline
            ap_uint<CHUNK_SIZE_BITS> beatChunks[CHUNKS_PER_BEAT];
            #pragma HLS array_partition variable=beatChunks complete
            intoChunks(data, beatChunks);
            for (int s = 0; s < Streams; s++) {
                #pragma HLS unroll
                scatter(beatChunks, isValidData[s], chunks[s], writeEnables[s]);
                counts[s] = popcount(isValidData[s]);
            }
        }

        /** One call handles at most one beat. ConnId must be unique per connection: the state lives in
        statics of the instantiation, so two connections with equal widths and depths would share it. */
        template <size_t ConnId, ethertype_or_tag Tag, int... Ws, size_t... Ds>
        inline void parseBeat(
            stream_widths_t<Ws...> widths,
            ring_depths_t<Ds...> depths,
            hls::stream<beat_t>& gatedStream,
            hls::stream<ctrl_status_t<sizeof...(Ws)>>& controlStream,
            hls::stream<ap_uint<Ws>>&... outStreams
        ) {
#pragma HLS pipeline II=1
            using ctrl_status_t = ctrl_status_t<sizeof...(Ws)>;

            // State kept across calls
            static connection_state state = connection_state::EXPECT_FRAME_START;
            static ap_uint<constants::FSN_WIDTH> expectedFSN = 0;

            // Ring buffer struct. One per stream
            static ring_buffers_t<ring_depths_t<Ds...>, stream_widths_t<Ws...>, RING_WRITE_PIPELINE_DELAY> buffers;
#pragma HLS reset variable=buffers

            // We also need static variables to make the ring buffer write independent of the current beat.
            // Writing happens always, not only if frame-type == DATA, so not the whole write-call is gated.
            // (Expensive part is computing the gate not the gating itself)
            // Per stream: the gathered chunks, the banks to write and their number (0 if not accepted),
            // set from the walked beat in every call
            static ap_uint<CHUNK_SIZE_BITS> ringBufferChunks[sizeof...(Ws)][CHUNKS_PER_BEAT];
            static ap_uint<CHUNKS_PER_BEAT> ringBufferWriteEnables[sizeof...(Ws)];
            static ap_uint<clog2(1 + CHUNKS_PER_BEAT)> ringBufferCounts[sizeof...(Ws)];
            #pragma HLS array_partition variable=ringBufferChunks complete dim=0
            #pragma HLS array_partition variable=ringBufferWriteEnables complete
            #pragma HLS array_partition variable=ringBufferCounts complete

            // Counter that decrements per beat. Decrementing is done in decode()
            static ap_uint<header_t::PAYLOAD_WIDTH> frameChunksLeft;

            // Everything to report to the controller_tx, sent as one status while no frame is in progress.
            // Static: it keeps what was collected during a frame, and a status whose send failed
            static pending_ctrl_status_t<sizeof...(Ws)> ctrlStatus;

            // Pipeline stage states
            using walked_beat_t = walked_beat_t<sizeof...(Ws)>;
            static decoded_beat_t decoded;
            static walked_beat_t walked;
            static bool previousBeatLastWasInFrame = true;
            static ap_uint<FRAME_TYPE_WIDTH> frameType;

            // Send what was collected up to the previous call. It sends the register as is, so no logic
            // lies in front of the FIFO write. The only write to controlStream
            if (state != connection_state::EXPECT_BEAT) {
                ctrlStatus.trySend(controlStream);
            }

            // Statuses of this call. Local, so their merges stay out of the recurrence on ctrlStatus;
            // they are added to it once at the end of the call
            pending_ctrl_status_t<sizeof...(Ws)> callStatus;

            // Set by the commit if the walked beat's payload goes into the rings
            bool acceptData = false;

            // Commit beat. Pipeline is: beat_t -> decoded_beat_t -> walked_beat_t -> commit
            // Updates state, expected FSN, credits, etc.
            auto commitBeat = [&](const walked_beat_t &beat) {
                // Return early if this beat was not valid
                if (!beat.valid) {
                    return;
                }

                // If we are in the process of discarding a frame, stop it here if the
                // frame ended
                if (state == connection_state::DISCARDING_INVALID_FRAME) {
                    if (beat.last) {
                        state = connection_state::EXPECT_FRAME_START;
                    }
                    return;
                }

                // On a bad FCS send a NACK and discard the rest of the frame
                if (beat.user) {
                    callStatus.add(ctrl_status_t::makeNACKImmediately(expectedFSN));
                    state = !beat.last ? connection_state::DISCARDING_INVALID_FRAME : connection_state::EXPECT_FRAME_START;
                    return;
                }

                // If the beat was the first in a frame, check:
                // Neither DATA nor PROBE? Discard.
                // FSN smaller than expected? Duplicate: Discard on DATA, ACK on PROBE
                if (beat.hasFrameHeader) {
                    // Neither DATA nor PROBE: discard.
                    if (beat.frameType != constants::FRAME_DATA && beat.frameType != FRAME_PROBE) {
                        // TODO: Error counter
                        state = !beat.last ? connection_state::DISCARDING_INVALID_FRAME : connection_state::EXPECT_FRAME_START;
                        return;
                    }
                    if (helpers::serialBefore(expectedFSN, beat.fsn)) {
                        callStatus.add(ctrl_status_t::makeNACKImmediately(expectedFSN));
                        state = beat.last ? connection_state::EXPECT_FRAME_START : connection_state::DISCARDING_INVALID_FRAME;
                        return;
                    }
                    if (beat.frameType == FRAME_DATA && helpers::serialBefore(beat.fsn, expectedFSN)) {
                        callStatus.add(ctrl_status_t::makeACKImmediately(expectedFSN));
                        state = !beat.last ? connection_state::DISCARDING_INVALID_FRAME : connection_state::EXPECT_FRAME_START;
                        return;
                    }
                    if (beat.frameType == FRAME_PROBE) {
                        callStatus.add(ctrl_status_t::makeACKImmediately(expectedFSN));
                    }
                }

                // Handle blocked entries
                if (beat.anyBlocked) {
                    callStatus.add(ctrl_status_t::template makeACK<true>(expectedFSN, beat.isBlocked, buffers));
                }

                // Only the decision: the payload is gathered in parallel to the commit and stored if accepted
                acceptData = beat.frameType == FRAME_DATA;

                // Update state
                if (beat.last) {
                    if (beat.frameType == FRAME_DATA) {
                        expectedFSN++;
                        callStatus.add(ctrl_status_t::makeFSNUpdate(expectedFSN));
                    }
                    state = connection_state::EXPECT_FRAME_START;
                } else {
                    state = connection_state::EXPECT_BEAT;
                }
            };


            // Credit check on every call, beat or not: report the limits of all streams whose credit update is due
            auto currentCreditStatus = ctrl_status_t::template makeACK<false>(expectedFSN, buffers);
            if (currentCreditStatus.changed != 0) {
                callStatus.add(currentCreditStatus);
            }

            // Always write. On beats without data, every valid is simply 0
            buffers.write(ringBufferChunks, ringBufferWriteEnables, ringBufferCounts);

            // Call reverse to shift all pipeline stages one step
            // Commit the walked beat (decides acceptData), collect its statuses in callStatus
            commitBeat(walked);

            // Gather the walked beat's payload always, in parallel to the commit.
            ap_uint<CHUNK_SIZE_BITS> gatheredChunks[sizeof...(Ws)][CHUNKS_PER_BEAT];
            ap_uint<CHUNKS_PER_BEAT> gatheredWriteEnables[sizeof...(Ws)];
            ap_uint<clog2(1 + CHUNKS_PER_BEAT)> gatheredCounts[sizeof...(Ws)];
            #pragma HLS array_partition variable=gatheredChunks complete dim=0
            #pragma HLS array_partition variable=gatheredWriteEnables complete
            #pragma HLS array_partition variable=gatheredCounts complete
            gatherDataSegments(walked.data, walked.isValidData, gatheredChunks, gatheredWriteEnables, gatheredCounts);
            for (int s = 0; s < sizeof...(Ws); s++) {
                #pragma HLS unroll
                for (int k = 0; k < CHUNKS_PER_BEAT; k++) {
                    #pragma HLS unroll
                    ringBufferChunks[s][k] = gatheredChunks[s][k];
                }
                ringBufferWriteEnables[s] = acceptData ? gatheredWriteEnables[s] : ap_uint<CHUNKS_PER_BEAT>(0);
                ringBufferCounts[s] = acceptData ? gatheredCounts[s] : ap_uint<clog2(1 + CHUNKS_PER_BEAT)>(0);
            }

            // Walk decoded beat, figuring out which chunks contain payload data and blocked entries
            walked = walked_beat_t::walk(decoded);

            // Read and decode new beat
            beat_t beat;
            bool readSuccess = gatedStream.read_nb(beat);
            decoded = decoded_beat_t::decode<Tag>(
                beat,
                readSuccess,
                previousBeatLastWasInFrame,
                frameType,
                frameChunksLeft
            );

            // Update from the decoded beat
            if (readSuccess) {
                previousBeatLastWasInFrame = beat.last;
                frameType = decoded.frameType;
                frameChunksLeft = decoded.chunksLeftAfter;
            }

            // One merge of this call's statuses into the collected one, sent from the next call on
            if (callStatus.pending) {
                ctrlStatus.add(callStatus.status);
            }

            // Try to empty streams
            buffers.pop(outStreams...);

        }
    } // namespace receiver
} // namespace lsp
#endif // LSP_RECEIVER_PARSE_BEAT_HPP
