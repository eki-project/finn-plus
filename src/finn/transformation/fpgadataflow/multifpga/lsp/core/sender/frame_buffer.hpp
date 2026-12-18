#ifndef LSP_SENDER_FRAME_BUFFER_HPP
#define LSP_SENDER_FRAME_BUFFER_HPP

#include <ap_int.h>
#include <hls_stream.h>

#include "comptime.hpp"
#include "constants.hpp"
#include "common.hpp"
#include "frame_closer.hpp"
#include "frame_lookup_table.hpp"
#include "helpers.hpp"
#include "utils.hpp"


namespace lsp {
    namespace sender {
        using namespace utils;
        using namespace helpers;

        /* Struct with information sent on state change to the PROBE trigger and builder.
        frameBuffer -> probe_planner_t */
        struct fb_probe_info_t {
            fsn_t fsn = 0;
            bool outstandingACK = false;
            bool replayActive = false;
            // Event, not state: true in the one message sent after the ring's fill level crossed the
            // PROBE threshold upwards. Not part of operator==.
            bool ringPressure = false;

            bool operator==(const fb_probe_info_t& other) const {
                #pragma HLS inline
                return fsn == other.fsn && outstandingACK == other.outstandingACK && replayActive == other.replayActive;
            }
            bool operator!=(const fb_probe_info_t& other) const { return !(*this == other); }
        };

        /* Store frames beat-wise. Earlier beats within a frame are further back. */
        template<int Depth, utils::ethertype_or_tag Tag>
        struct frame_buffer_t {
            static constexpr int PosWidth = clog2(Depth);
            using position_t = ap_uint<PosWidth>;
            using keep_t = ap_uint<constants::BEAT_WIDTH / 8>;
            using chunk_index = ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)>;
            static constexpr int HeaderOffset = utils::getOffsetFromEthertype(Tag);
            static constexpr int HeaderChunks = utils::l2HeaderChunks(Tag) + 1;
            // Fill level in slots at which the PROBE planner is notified of ring pressure
            static constexpr int ProbeThreshold = Depth / 2;
            // A frame of MAX_BEATS_PER_FRAME beats, the slot reserved for beat 0 of the next frame and the
            // one slot run() keeps free must fit.
            static_assert(Depth >= constants::MAX_BEATS_PER_FRAME + 2,
                "Depth must be at least MAX_BEATS_PER_FRAME + 2, or a maximum size frame never fits.");
            // position_t wraps at Depth, which hasSpace and aboveThreshold in run() rely on
            static_assert(helpers::isPow2(Depth), "Depth must be a power of 2.");


            /**** STATE ****/
            // Information for the PROBE planner
            fb_probe_info_t probeInfo;

            // Points to the next free slot behind the open frame
            position_t front = 1;
            fsn_t frontFSN = 0;
            fsn_t lastACKedFSN = 0;

            // Lookup result of a NACK, applied in the next call
            frame_entry_t<PosWidth> nackEntry;
            bool nackPending = false;
            position_t replayEnd = 0;
            bool nackReplayInProgress = false;

            // Points to current read position (equal to or behind reservedHeaderSlot)
            position_t head = 0;

            // Points to the last valid beat
            position_t tail = 0;

            // Only the data is stored. last, keep and strb are derived from payloadChunks of beat 0 when
            // the frame is read
            ap_uint<constants::BEAT_WIDTH> entries[Depth];
            frame_lookup_table<Depth> fsnTable;

            // Whether used was at or above ProbeThreshold in the previous call, to detect the upward crossing
            bool wasAboveThreshold = false;
            // Set at the upward crossing, cleared once a message with ringPressure is written to the
            // PROBE planner
            bool ringPressurePending = false;


            /**** WRITING ****/
            // Beats already received and written for this current frame
            position_t beatsThisFrame = 0;

            // We first receive every beat after the first, and the first beat (header beat) arrives last.
            // Here we store which slot the header will be inserted to when it arrives.
            position_t reservedHeaderSlot = 0;


            /**** READING ****/
            // Beats left to be sent out. Is initialized to 0, and set to the remaining beat count after the first beat was sent out
            beat_count_t beatsLeft = 0;

            // Chunks in the last beat (last beat may only be partly used/filled). Initialized when reading beat0 of a frame.
            chunk_index lastBeatChunks = constants::CHUNKS_PER_BEAT;


            /* Insert a beat. On beat 0 make an entry into frame lookup table and increment internal FSN counter.
            Does _NOT_ check for space: run() only calls it if a slot is free. */
            void insert(const assembled_beat_t &assembled) {
                #pragma HLS inline
                if (assembled.isHead) {
                    // Beat 0 completes the frame. front is reserved for beat 0 of the next frame.
                    entries[reservedHeaderSlot] = assembled.data;
                    fsnTable.insert(frontFSN, frame_entry_t<PosWidth>{reservedHeaderSlot, beatsThisFrame + 1});
                    reservedHeaderSlot = front;
                    beatsThisFrame = 0;
                    frontFSN++;
                } else {
                    entries[front] = assembled.data;
                    beatsThisFrame++;
                }
                front++;
            }

            /* Build a probe info. Compared (and maybe sent) in `run()`. */
            fb_probe_info_t generateProbeInfo() {
                #pragma HLS inline
                fb_probe_info_t info;
                info.fsn = frontFSN;
                info.outstandingACK = frontFSN != lastACKedFSN;
                info.replayActive = nackPending || nackReplayInProgress;
                info.ringPressure = ringPressurePending;
                return info;
            }

            void run(
                hls::stream<assembled_beat_t> &fromAssembly,
                hls::stream<ctrl_message_t> &fromCtrl,
                hls::stream<fb_probe_info_t> &toProbe,
                hls::stream<beat_t> &toSend
            ) {
                #pragma HLS inline
                #pragma HLS bind_storage variable=entries type=ram_s2p impl=bram
                #pragma HLS dependence variable=fsnTable.entries inter false
                assembled_beat_t currentAssembledBeat;
                ctrl_message_t currentCtrl;

                // During a replay from frame N, an ACK for N+1 (in flight before the NACK) moves tail past
                // head. The replay still reads the slots between head and tail, so the used slots are
                // counted from whichever of head and tail lies further behind front.
                // While jumpAhead is set, head jumps back to nackEntry.pos or replays from it, so nackEntry.pos
                // is counted as a third such pointer: an ACK may move tail past nackEntry.pos before the jump.
                // hasSpace and aboveThreshold test each counted pointer on its own and combine the results, so
                // no maximum of the distances is computed.
                const bool jumpAhead = nackPending || nackReplayInProgress;
                const position_t behindHead = front - head;
                const position_t behindTail = front - tail;
                const position_t behindNack = front - nackEntry.pos;

                // Send probe info on state change, or once per upward crossing of ProbeThreshold.
                // probeInfo and ringPressurePending only change on a successful write, so a failed write
                // is repeated in the next call.
                const fb_probe_info_t newProbeInfo = generateProbeInfo();
                if (newProbeInfo != probeInfo || ringPressurePending) {
                    if (toProbe.write_nb(newProbeInfo)) {
                        probeInfo = newProbeInfo;
                        ringPressurePending = false;
                    }
                }
                // Set after the write, so the crossing is sent in the next call
                // At least ProbeThreshold = Depth / 2 slots are used if the top bit of one counted distance is set
                const bool aboveThreshold = behindHead[PosWidth - 1] || behindTail[PosWidth - 1]
                    || (jumpAhead && behindNack[PosWidth - 1]);
                if (aboveThreshold && !wasAboveThreshold) {
                    ringPressurePending = true;
                }
                wasAboveThreshold = aboveThreshold;

                // A slot is free if fewer than Depth - 1 slots are used. One slot always stays free, so
                // front never reaches the older of head and tail.
                // Computed before processACK(), so it uses the tail register of the previous call and not the
                // fsnTable read of processACK().
                // Depth - 1 slots are used exactly if a counted pointer is at front + 1: that slot lies Depth - 1
                // slots behind front, since position_t wraps at Depth.
                const position_t afterFront = front + 1;
                const bool hasSpace = head != afterFront && tail != afterFront && !(jumpAhead && nackEntry.pos == afterFront);

                // Apply the NACK looked up in the previous call, so that the address of entries[head]
                // comes from a register and not from the lookup table read.
                // Waits until the frame at head is written to toSend completely: a frame cut off without
                // last would merge with the replayed frame on the link.
                if (nackReplayInProgress && head == replayEnd) {
                    nackReplayInProgress = false;
                }
                if (nackPending && beatsLeft == 0) {
                    replayEnd = head;
                    head = nackEntry.pos;
                    nackPending = false;
                    nackReplayInProgress = true;
                }

                // Handle control streams
                if (fromCtrl.read_nb(currentCtrl)) {
                    // ACK and NACK both need the entry of currentCtrl.fsn. One read for both keeps
                    // fsnTable.entries at one read per call.
                    const frame_entry_t<PosWidth> entry = fsnTable.getEntry(currentCtrl.fsn);
                    if (currentCtrl.type == message_type::ACK) {
                        processACK(currentCtrl.fsn, entry);
                    } else if (currentCtrl.type == message_type::NACK) {

                        processNACK(currentCtrl.fsn, entry);
                    }
                }

                // Read if available
                tryReadInto(toSend);

                // Handle insertion
                if (hasSpace && fromAssembly.read_nb(currentAssembledBeat)) {
                    insert(currentAssembledBeat);
                }
            }

            /* keep with the first `chunks` chunks of a beat valid. */
            static keep_t tkeepFromChunkCount(const chunk_index &chunks) {
                #pragma HLS inline
                keep_t keep = 0;
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    // Assigned in every iteration: a conditional assignment becomes a select on all of keep,
                    // and the selects of the iterations form a chain
                    chunk<constants::CHUNK_SIZE_BYTES>(keep, i) =
                        i < chunks ? ap_uint<constants::CHUNK_SIZE_BYTES>(-1) : ap_uint<constants::CHUNK_SIZE_BYTES>(0);
                }
                return keep;
            }

            /* Try to read a beat from the head pointer, advancing it. Only complete frames are read, so if
            the head is at reservedHeaderSlot, this does nothing. */
            void tryReadInto(hls::stream<beat_t> &out) {
                #pragma HLS inline
                if (head == reservedHeaderSlot) {
                    return;
                }
                const ap_uint<constants::BEAT_WIDTH> data = entries[head];
                const bool isHead = beatsLeft == 0;

                // Beat 0: its payloadChunks gives the length of the frame
                const messages::header_t header = messages::header_t::unpack(
                    data.range(HeaderOffset + messages::header_t::WIDTH - 1, HeaderOffset)
                );
                const ap_uint<clog2(HeaderChunks + constants::MAX_PAYLOAD_CHUNKS)> lastChunkIndex =
                    HeaderChunks + header.payloadChunks - 1;

                beat_t beat;
                beat.data = data;
                const bool singleBeat = header.payloadChunks <= constants::CHUNKS_PER_BEAT - HeaderChunks;

                // Last beat either if the frame only has one beat, or if this beat was the last one to be read
                const bool isLast = (isHead && singleBeat) || beatsLeft == 1;
                beat.last = isLast;

                // Calculate keep and strobe. User is set by the CMAC
                beat.keep = (!isHead && beatsLeft == 1) ? tkeepFromChunkCount(lastBeatChunks) : ~keep_t(0);
                beat.strb = beat.keep;
                beat.user = 0;
                if (out.write_nb(beat)) {
                    head++;
                    if (isHead) {
                        // Beats of the frame behind beat 0, and chunks in its last beat
                        beatsLeft = lastChunkIndex / constants::CHUNKS_PER_BEAT;
                        lastBeatChunks = lastChunkIndex % constants::CHUNKS_PER_BEAT + 1;
                    } else {
                        beatsLeft--;
                    }
                }
            }

            /* Process a NACK with the supplied FSN. Look up the position of the frame in the ring buffer;
            the next call moves the head pointer back to it. Also advances the tail, since a NACK for a replay
            from frame N implicitly is also an ACK for N-1 and smaller. */
            void processNACK(const fsn_t &expectedFSN, const frame_entry_t<PosWidth> &entry) {
                #pragma HLS inline
                // Every frame is acked, so there is nothing to replay. The lookup table has no entry for
                // frontFSN yet and would return the one of frontFSN - Depth.
                processACK(expectedFSN, entry);
                if (expectedFSN != frontFSN && !nackReplayInProgress && !nackPending) {
                    nackEntry = entry;
                    nackPending = true;
                }
            }

            /* Process an ACK with the supplied FSN. Moves forward the tail pointer and drops the entries
            up until the supplied FSN from the frame lookup table. */
            void processACK(const fsn_t &expectedFSN, const frame_entry_t<PosWidth> &entry) {
                #pragma HLS inline
                fsnTable.dropUntil(expectedFSN);
                lastACKedFSN = expectedFSN;
                if (expectedFSN == frontFSN) {
                    // Every frame is acked and the lookup table has no entry for frontFSN yet: the ring is
                    // empty up to the start of the frame currently being inserted
                    tail = reservedHeaderSlot;
                } else {
                    tail = entry.pos;
                }
            }

        };

        /* hls::task needs a free function. Every connection gets its own instantiation through Conn,
        and with it its own buffer. */
        template<int Conn, int Depth, utils::ethertype_or_tag Tag>
        void frameBuffer(
            hls::stream<assembled_beat_t> &fromAssembly,
            hls::stream<ctrl_message_t> &fromCtrl,
            hls::stream<fb_probe_info_t> &toProbe,
            hls::stream<beat_t> &toSend
        ) {
            #pragma HLS pipeline II=1
            static frame_buffer_t<Depth, Tag> buffer;
            buffer.run(fromAssembly, fromCtrl, toProbe, toSend);
        }
    }
}


#endif
