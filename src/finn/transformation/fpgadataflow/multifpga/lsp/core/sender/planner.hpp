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
            int Connection, utils::ethertype_or_tag Tag, uint64_t SourceMAC, uint64_t TargetMAC, int BufferDepth, int... Ws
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
            using chunk_t = ap_uint<constants::CHUNK_SIZE_BITS>;
            using valid_bytes_t = decltype(messages::max_size_segment_t::validBytesLastChunk);

            /* A word read from one of the input streams, with what the layout needs to know about it. */
            struct word_slot_t {
                chunked_word_t<MaxChunkWidth, constants::CHUNK_SIZE_BITS> word;
                stream_index index;             // Stream the word came from
                wordchunk_index widthChunks;    // Payload chunks, 0 for a BLOCKED report
                valid_bytes_t lastChunkBytes;   // Valid bytes in the last payload chunk
            };

            enum class PlaceResult {
                IDLE,       // No word to place; close frame IFF the link is soon free, otherwise stay open
                PLACED,     // A word (or a part of it) was placed, the beat stays open
                BEAT_DONE   // The beat is complete and is emitted in this call
            };

            /* PREFETCH STATE */
            round_robin_selector_t<Streams> selector; // TODO: Parallel select to commit multiple narrow words at once
            word_slot_t next;
            bool nextValid = false;

            /* WORD STATE: the word being placed, possibly over several beats */
            word_slot_t current;
            wordchunk_index chunkInWord = 0;    // Payload chunks of current already placed. 0: take the next word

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
                next.lastChunkBytes = getParameterPackValue<constants::validBytesLastChunk(Ws)...>(index);
                nextValid = true;
            }

            /* Place one word, or the part of it that fits, into the open beat, as a segment header
            followed by the payload. Fills a single chunk left at the end with a filler. */
            PlaceResult placeWord() {
                if (chunkInWord == 0) {
                    if (!nextValid) {
                        // No word to place. If the link is soon free, end a beat that holds entries here, so
                        // that the frame closes with it. The rest of the beat is padding, which only the last
                        // beat of a frame may have.
                        const chunk_index beatStart = beatIsHeader ? chunk_index(L2Chunks + 1) : chunk_index(0);
                        return linkSoonFree && currentChunk != beatStart ? PlaceResult::BEAT_DONE : PlaceResult::IDLE;
                    }
                    current = next;
                    nextValid = false; // prefetchWord refills it in the same call
                }

                // Determine the end of this word's segment in this beat
                const chunk_index free = constants::CHUNKS_PER_BEAT - currentChunk;
                const wordchunk_index remainingInWord = current.widthChunks - chunkInWord;
                const bool fitsInBeat = remainingInWord + 1 <= free;
                const chunk_index endChunk = fitsInBeat
                    ? chunk_index(currentChunk + 1 + remainingInWord)
                    : chunk_index(constants::CHUNKS_PER_BEAT);

                // Only the segment that ends the word has a partial last chunk; a BLOCKED report has no
                // payload and writes 0.
                const valid_bytes_t validBytes = current.word.blocked
                    ? valid_bytes_t(0)
                    : (fitsInBeat ? current.lastChunkBytes : valid_bytes_t(constants::CHUNK_SIZE_BYTES));
                const chunk_t header = messages::segmentHeader(current.index, endChunk - currentChunk - 1, validBytes);

                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    if (i == currentChunk) {
                        beatChunks[i] = header;
                    } else if (i > currentChunk && i < endChunk) {
                        beatChunks[i] = current.word.chunk(chunkInWord + i - currentChunk - 1);
                    }
                }

                // Every segment has a header, so its payload is one chunk less than its length
                chunkInWord += endChunk - currentChunk - 1;
                totalChunks += endChunk - currentChunk;
                currentChunk = endChunk;
                if (chunkInWord == current.widthChunks) {
                    chunkInWord = 0;
                }

                // A single chunk left cannot hold a segment, since that needs a header and a payload chunk
                if (currentChunk == constants::CHUNKS_PER_BEAT - 1) {
                    beatChunks[constants::CHUNKS_PER_BEAT - 1] = messages::fillerHeader();
                    totalChunks++;
                    return PlaceResult::BEAT_DONE;
                }
                return currentChunk == constants::CHUNKS_PER_BEAT ? PlaceResult::BEAT_DONE : PlaceResult::PLACED;
            }

            /* The open beat as one word. Beat 0 gets the L2 and LSP headers in front of its entries.
            payloadChunks is only known when the frame closes, so it is 0 here and filled in downstream. */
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

            void run(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams,
                hls::stream<ap_uint<1>> &soonFree,
                hls::stream<ap_uint<clog2(1 + BufferDepth)>> &beatsFreed,
                hls::stream<planned_beat_t> &outBeats
            ) {
                #pragma HLS pipeline II=1
                updateFromStream(soonFree, linkSoonFree);

                // Check whether the word that is about to be placed, is set into the
                // last possible beat of a frame
                const payload_chunks_t chunksBefore = totalChunks;

                // Place the newest word
                const PlaceResult result = placeWord();
                const bool beatDone = result == PlaceResult::BEAT_DONE;

                // Fetch the word for the next call. Placed before the close logic, which it does not
                // depend on, so that its FIFO read is not scheduled behind it.
                prefetchWord(inStreams...);

                // closeWithBeat: Word was written. Link: soon free or frame approaches its limit.
                // closeWithoutBeat: No word written. Link: soon free. Frame already has > 0 beats.
                const bool closeWithBeat = beatDone && (linkSoonFree || isLastBeatOfFrame(chunksBefore));
                const bool closeWithoutBeat = result == PlaceResult::IDLE && linkSoonFree && chunksBefore != 0;
                const bool closeNow = closeWithBeat || closeWithoutBeat;

                if (beatDone || closeNow) {
                    outBeats.write(planned_beat_t{finalizeBeat(), beatIsHeader, closeNow, totalChunks, beatDone});
                    startNewBeat(closeNow);
                }
            }

        };
    }
}
#endif
