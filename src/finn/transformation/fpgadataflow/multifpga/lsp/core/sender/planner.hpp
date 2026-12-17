#ifndef LSP_SENDER_PLANNER_HPP
#define LSP_SENDER_PLANNER_HPP


#include <ap_int.h>
#include <hls_stream.h>
#include "common.hpp"
#include "comptime.hpp"
#include "constants.hpp"
#include "helpers.hpp"
#include "stream_gate.hpp"
#include "utils.hpp"

using namespace lsp;
using namespace helpers;
using namespace lsp::sender;


namespace lsp {
    namespace sender {
        using payload_chunks_t = decltype(messages::header_t::payloadChunks);

        struct planned_beat_t {
            ap_uint<constants::BEAT_WIDTH> data;
            bool isHeader;
            bool closesFrame;
            payload_chunks_t payloadChunks;

            // If we dont have any more data, but the frame must close, so we send one extra
            // planned_beat_t with hasData = false. The beat data is ignored, but the frame is closed.
            bool hasData;
        };

        template<
            int Connection, utils::ethertype_or_tag Tag, uint64_t SourceMAC, uint64_t TargetMAC, int... Ws
        >
        struct planner_t {
            static constexpr int Streams = sizeof...(Ws);
            static_assert(
                Streams <= constants::MAX_STREAMS_PER_CONNECTION,
                "Too many streams: the stream IDs must leave FILLER_STREAM_ID free"
            );
            // validBytesLastChunk counts whole bytes. The sum of the remainders is 0 only if every one is
            static_assert(widthSum<(Ws % 8)...>() == 0, "Every stream width must be a multiple of 8 bits");
            static_assert(
                messages::header_t::WIDTH == constants::CHUNK_SIZE_BITS,
                "The LSP header is expected to fill exactly one chunk"
            );
            static constexpr int MaxChunkWidth = maxOf<constants::chunksPerWord(Ws)...>();
            static constexpr int L2Chunks = utils::l2HeaderChunks(Tag);
            // A frame only closes for being full at the end of a full beat, so only whole beats count
            static constexpr int MaxBeatsPerFrame = utils::maxFullBeatsPerFrame<Tag>();

            using stream_index = ap_uint<clog2(1 + Streams)>;
            using chunk_index = ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)>;
            using wordchunk_index = ap_uint<clog2(1 + MaxChunkWidth)>;
            // Chunks of a segment, its header plus payload: up to 1 + MaxChunkWidth
            using segment_chunks_t = ap_uint<clog2(2 + MaxChunkWidth)>;
            // currentChunk + segment chunks: up to CHUNKS_PER_BEAT + 1 + MaxChunkWidth
            using word_end_t = ap_uint<clog2(constants::CHUNKS_PER_BEAT + 2 + MaxChunkWidth)>;
            using chunk_t = ap_uint<constants::CHUNK_SIZE_BITS>;
            using valid_bytes_t = decltype(messages::max_size_segment_t::validBytesLastChunk);

            /* A word read from one of the input streams, with what the layout needs to know about it. */
            struct word_slot_t {
                chunked_word_t<MaxChunkWidth, constants::CHUNK_SIZE_BITS> word;
                stream_index index;             // Stream the word came from
                wordchunk_index widthChunks;    // Payload chunks, 0 for a BLOCKED report
                // widthChunks + 1, the chunks of the word's segment with its header. Stored, so that
                // placeWord() does not wait for that addition
                segment_chunks_t segmentChunks;
                valid_bytes_t lastChunkBytes;   // Valid bytes in the last payload chunk
            };

            /* Outcome of placeWord(). Neither flag set: a word (or a part of it) was placed, the open beat
            stays open. Two flags instead of an enum, so that HLS does not encode and decode the outcome on the
            critical path. */
            struct place_result_t {
                bool idle;      // No word to place, and the open beat is not done. run() closes the frame
                                // without a beat if linkSoonFree is set and earlier beats of the frame are out
                bool beatDone;  // The beat is complete and is emitted in this call
            };

            /* GENERAL STATE */
            // Set if no stream has words and no beat is being constructed
            bool idle = false;

            /* PREFETCH STATE */
            round_robin_selector_t<Streams> selector; // TODO: Parallel select to place multiple narrow words per call
            word_slot_t next;
            bool nextValid = false;

            /* WORD STATE: the word being placed, possibly over several beats */
            word_slot_t current;
            wordchunk_index chunkInWord = 0;        // Payload chunks of current already placed
            // Payload chunks of current not placed yet, valid while needWord is not set. Stored instead of
            // computed as current.widthChunks - chunkInWord, so that placeWord() does not wait for that
            // subtraction
            wordchunk_index remainingChunks = 0;
            // remainingChunks + 1, the chunks of the next segment of current with its header. Stored for
            // the same reason as remainingChunks
            segment_chunks_t remainingSegmentChunks = 0;
            // Set once current is placed completely: placeWord() then takes next as the new current
            bool needWord = true;

            /* BEAT STATE */
            chunk_t beatChunks[constants::CHUNKS_PER_BEAT];    // Entries only; finalizeBeat adds the headers of beat 0
            bool beatIsHeader = true;                           // Beat 0 of a frame
            chunk_index currentChunk = L2Chunks + 1;            // Next free chunk in the beat

            /* FRAME STATE */
            fsn_t currentFSN = 0;
            payload_chunks_t totalChunks = 0;   // Entry chunks of the open frame so far

            /* LINK STATE */
            ap_uint<1> linkSoonFree = 0;    // Last value from soonFree, whose writer only writes on changes

            /* Fetch word from FIFO and store it in registers, ready for consumption by placeWord.
            Only refills an empty register, so that a word not yet taken is kept. */
            void prefetchWord(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams
            ) {
                if (nextValid) {
                    return;
                }
                const stream_index index = selector.select(inStreams...);
                if (index == Streams) {
                    return;
                }
                selector.advancePast(index);
                next.index = index;
                next.word = readStreamAt<decltype(next.word)>(index, inStreams...);
                next.widthChunks = next.word.blocked ? 0 : getParameterPackValue<constants::chunksPerWord(Ws)...>(index);
                next.segmentChunks = next.word.blocked ? 1 : getParameterPackValue<(constants::chunksPerWord(Ws) + 1)...>(index);
                next.lastChunkBytes = getParameterPackValue<constants::validBytesLastChunk(Ws)...>(index);
                nextValid = true;
            }

            /* Place one word, or the part of it that fits, into the open beat, as a segment header
            followed by the payload. Fills a single chunk left at the end with a filler. */
            place_result_t placeWord() {
                if (needWord && !nextValid) {
                    // No word to place. If linkSoonFree is set and the open beat holds entries, the open
                    // beat is done (flush), and run() closes the frame with this beat.
                    // The chunks behind the entries stay padding, which only the last beat of a frame may have.
                    const chunk_index beatStart = beatIsHeader ? chunk_index(L2Chunks + 1) : chunk_index(0);
                    const bool flush = linkSoonFree && currentChunk != beatStart;
                    return place_result_t{!flush, flush};
                }
                // True if this call places next as the new current. Kept, since the block below clears
                // needWord
                const bool takesNext = needWord;
                const wordchunk_index remainingInWord = takesNext ? next.widthChunks : remainingChunks;
                if (needWord) {
                    current = next;
                    needWord = false;
                    nextValid = false; // prefetchWord() refills next in the same call
                }

                // Chunk behind the segment if the rest of the word fits into the open beat. fitsInBeat,
                // beatDone, needsFiller and the loop below all compare against wordEnd, so they wait for
                // one addition only. Both candidates are added in parallel, and takesNext selects one
                // afterwards, so the select of remainingInWord is not in front of the addition
                const word_end_t wordEndOfNext = currentChunk + next.segmentChunks;
                const word_end_t wordEndOfCurrent = currentChunk + remainingSegmentChunks;
                const word_end_t wordEnd = takesNext ? wordEndOfNext : wordEndOfCurrent;
                // The rest of the word fits behind its segment header
                const bool fitsInBeat = wordEnd <= constants::CHUNKS_PER_BEAT;
                // The beat is done if at most one chunk is left behind the segment
                const bool beatDone = wordEnd >= constants::CHUNKS_PER_BEAT - 1;
                // A single chunk left behind the segment gets a filler: a segment needs at least two
                // chunks, its header and one payload chunk
                const bool needsFiller = wordEnd == constants::CHUNKS_PER_BEAT - 1;
                // Computed from currentChunk alone, in parallel with wordEnd
                const chunk_index payloadToBeatEnd = constants::CHUNKS_PER_BEAT - 1 - currentChunk;
                const chunk_index segmentPayload = fitsInBeat ? chunk_index(remainingInWord) : payloadToBeatEnd;
                const chunk_index endChunk = fitsInBeat ? chunk_index(wordEnd) : chunk_index(constants::CHUNKS_PER_BEAT);

                // Only the segment that ends the word has a partial last chunk; a BLOCKED report has no
                // payload and writes 0.
                const valid_bytes_t validBytes = current.word.blocked
                    ? valid_bytes_t(0)
                    : (fitsInBeat ? current.lastChunkBytes : valid_bytes_t(constants::CHUNK_SIZE_BYTES));
                const chunk_t header = messages::segmentHeader(current.index, segmentPayload, validBytes);

                // The payload goes into the chunks i with currentChunk < i < endChunk. The loop checks
                // i < endChunk without endChunk: if the word does not fit, the segment fills the beat,
                // so every i is below endChunk, and otherwise endChunk is wordEnd
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    if (i == currentChunk) {
                        beatChunks[i] = header;
                    } else if (i > currentChunk && (!fitsInBeat || i < wordEnd)) {
                        beatChunks[i] = current.word.chunk(chunkInWord + i - currentChunk - 1);
                    }
                }
                if (needsFiller) {
                    beatChunks[constants::CHUNKS_PER_BEAT - 1] = messages::fillerHeader();
                }

                // A segment is its header plus segmentPayload; a filler adds one more entry
                totalChunks += segmentPayload + 1 + needsFiller;
                // If beatDone is set, startNewBeat() overwrites currentChunk for the next beat
                currentChunk = endChunk;
                if (fitsInBeat) {
                    chunkInWord = 0;
                    needWord = true;
                } else {
                    chunkInWord += segmentPayload;
                    remainingChunks = remainingInWord - segmentPayload;
                    remainingSegmentChunks = remainingInWord + 1 - segmentPayload;
                }
                return place_result_t{false, beatDone};
            }

            /* The open beat as one word. Beat 0 gets the L2 and LSP headers in front of its entries.
            payloadChunks is only known when the frame closes. It is 0 here, and frame_closer_t fills it in. */
            ap_uint<constants::BEAT_WIDTH> finalizeBeat() const {
                ap_uint<constants::BEAT_WIDTH> data = fromChunks(beatChunks);
                if (beatIsHeader) {
                    const auto headers = messages::makeFrameHeaders<Tag, SourceMAC, TargetMAC>(
                        messages::header_t::make(constants::FRAME_DATA, currentFSN, 0)
                    );
                    data.range(headers.width - 1, 0) = headers;
                }
                return data;
            }

            /* Whether the open beat is the last one a frame may have based on the maximum frame length
            in chunks. */
            bool isLastBeatOfFrame(payload_chunks_t chunksBefore) const {
                return int(chunksBefore) + L2Chunks + 1 >= (MaxBeatsPerFrame - 1) * constants::CHUNKS_PER_BEAT;
            }

            /* Start the next beat after one was emitted, as beat 0 of a new frame if the frame closed. */
            void startNewBeat(bool newFrame) {
                beatIsHeader = newFrame;
                currentChunk = newFrame ? chunk_index(L2Chunks + 1) : chunk_index(0);
                if (newFrame) {
                    totalChunks = 0;
                    currentFSN++;
                }
            }

            /* Return whether all streams are empty. */
            bool noStreamHasWord(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams
            ) {
                bool allEmpty = true;
                bool empties[] = {inStreams.empty()...};
                for (int i = 0; i < sizeof...(Ws); i++) {
                    #pragma HLS unroll
                    allEmpty &= empties[i];
                }
                return allEmpty;
            }

            void run(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams,
                hls::stream<ap_uint<1>> &soonFree,
                hls::stream<planned_beat_t> &outBeats,
                hls::stream<bool> &outIdle
            ) {
                #pragma HLS pipeline II=1
                updateFromStream(soonFree, linkSoonFree);

                // Check whether the word that is about to be placed, is set into the
                // last possible beat of a frame
                const payload_chunks_t chunksBefore = totalChunks;

                // True if the frame must close once its open beat is done: linkSoonFree is set, or the
                // open beat is the last one the frame may have.
                // Computed from registers only, so it is known before placeWord() returns. closeNow below
                // then only waits for result.beatDone.
                const bool closeAfterBeat = linkSoonFree || isLastBeatOfFrame(chunksBefore);

                // Place the newest word
                const place_result_t result = placeWord();

                // Send a message if the idle status changed
                const bool newIdle = noStreamHasWord(inStreams...) && result.beatDone;
                if (newIdle != idle) {
                    outIdle.write(newIdle);
                    idle = newIdle;
                }

                // Fetch the word for the next call. Called before closeWithoutBeat and closeNow are
                // computed, since prefetchWord() does not depend on them. Otherwise HLS schedules the FIFO
                // read of prefetchWord() after closeNow.
                prefetchWord(inStreams...);

                // With beat: Word was written. Link: soon free or frame approaches its limit.
                // closeWithoutBeat: No word written. Link: soon free. Frame already has > 0 beats.
                const bool closeWithoutBeat = result.idle && linkSoonFree && chunksBefore != 0;
                const bool closeNow = result.beatDone ? closeAfterBeat : closeWithoutBeat;

                if (result.beatDone || closeWithoutBeat) {
                    outBeats.write(planned_beat_t{finalizeBeat(), beatIsHeader, closeNow, totalChunks, result.beatDone});
                    startNewBeat(closeNow);
                }
            }

        };
    }
}
#endif
