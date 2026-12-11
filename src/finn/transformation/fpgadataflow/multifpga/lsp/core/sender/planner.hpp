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
        };

        enum class ChunkType : unsigned char {
            ETH_HEADER,
            LSP_HEADER,
            DATA_HEADER,
            DATA_SEGMENT,
            FILLER_HEADER
        };

        /* The beat the planner is filling, one word per call. Once isDone is set, it is joined into a
        planned_beat_t and emitted. */
        template<int Connection, int BufferDepth, int... Ws>
        struct _internal_planned_beat_t {
            static constexpr int Streams = sizeof...(Ws);
            static constexpr int MaxChunkWidth = maxOf<constants::chunksPerWord(Ws)...>();
            using stream_index = ap_uint<clog2(1 + Streams)>;
            using chunk_index = ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)>;
            using wordchunk_index = ap_uint<clog2(1 + MaxChunkWidth)>;

            // Flag to mark if this planned beat is done, since the planner returns the beat
            // every cycle. Only if isDone is set, is it emitted.
            bool isDone = false;

            // Set if this is the first beat of a frame, which holds the L2 and LSP headers. Passed
            // on in planned_beat_t.
            bool isHeader;

            // Per chunk: Which stream does the data come from? Also set for headers.
            // TODO: Can be removed?
            stream_index selectedStreams[constants::CHUNKS_PER_BEAT];

            // Per chunk: Which type does this chunk have?
            ChunkType chunkType[constants::CHUNKS_PER_BEAT];

            // We store the data here already, ready to be emitted.
            // Necessary since bufferedWord is overwritten after each word read, and
            // the data was already popped from the FIFO.
            ap_uint<constants::CHUNK_SIZE_BITS> preparedChunks[constants::CHUNKS_PER_BEAT];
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
            static constexpr int MaxChunkWidth = maxOf<constants::chunksPerWord(Ws)...>();
            static constexpr int L2Chunks = utils::getOffsetFromEthertype(Tag) / constants::CHUNK_SIZE_BITS;

            fsn_t currentFSN = 0;

            using stream_index = ap_uint<clog2(1 + Streams)>;
            using chunk_index = ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)>;
            using wordchunk_index = ap_uint<clog2(1 + MaxChunkWidth)>;
            using _planned_beat_t = _internal_planned_beat_t<Connection, BufferDepth, Ws...>;
            using segment_t = messages::data_segment_t<constants::MAX_SEGMENT_PAYLOAD_WIDTH>;
            using valid_bytes_t = decltype(segment_t::validBytesLastChunk);

            /* PREFETCH STATE */
            round_robin_selector_t<Streams> selector; // TODO: Parallel select to commit multiple narrow words at once
            stream_index nextIndex;
            chunked_word_t<MaxChunkWidth, constants::CHUNK_SIZE_BITS> nextWord;
            bool nextWordValid = false;
            wordchunk_index nextWordWidthChunks;
            valid_bytes_t nextLastChunkBytes;

            /* PLANNER STATE */
            stream_index index;
            chunk_index currentChunk = L2Chunks + 1;       // Chunk in beat
            wordchunk_index chunkInWord = 0;    // Chunk in word
            chunked_word_t<MaxChunkWidth, constants::CHUNK_SIZE_BITS> bufferedWord;
            bool isInitialBeat = true;          // For L2 and LSP header insertion
            _planned_beat_t planned;
            payload_chunks_t totalChunks = 0;           // Entry chunks of the open frame so far
            payload_chunks_t closedFrameChunks = 0;     // totalChunks of the frame closed last, emitted with its last beat
            bool closesFrame = false;

            void insertInitialBeatHeaders(_planned_beat_t &planned) {
                static_assert(
                    messages::header_t::WIDTH == constants::CHUNK_SIZE_BITS,
                    "The LSP header is expected to fill exactly one chunk"
                );
                const ap_uint<constants::BEAT_WIDTH> l2Header = utils::ethernetHeader<Tag, SourceMAC, TargetMAC>();

                // payloadChunks is only known when the frame closes, so it is a placeholder here and the
                // LSP header has to be written again then
                messages::header_t header;
                header.version = constants::CURRENT_VERSION;
                header.frameType = constants::FRAME_DATA;
                header.flags = 0;
                header.frameSequenceNumber = currentFSN;
                header.payloadChunks = 0;
                header._reserved = 0;

                // Already write chunks for the L2 header
                for (int i = 0; i < L2Chunks; i++) {
                    #pragma HLS unroll
                    planned.chunkType[i] = ChunkType::ETH_HEADER;
                    planned.preparedChunks[i] = l2Header.range(
                        (i + 1) * constants::CHUNK_SIZE_BITS - 1, i * constants::CHUNK_SIZE_BITS
                    );
                }

                // Write the LSP header
                planned.chunkType[L2Chunks] = ChunkType::LSP_HEADER;
                planned.preparedChunks[L2Chunks] = header.pack();
                planned.isHeader = true;
            }

            /* Fetch word from FIFO and store it in registers, ready for consumption by the planner stage.
            Only refills an empty register, so that a word not yet taken by the planner is kept. */
            void prefetchWord(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams
            ) {
                if (nextWordValid) {
                    return;
                }
                nextIndex = selector.select(inStreams...);
                if (nextIndex == Streams) {
                    return;
                }
                selector.advancePast(nextIndex);
                nextWord = readStreamAt<decltype(nextWord)>(nextIndex, inStreams...);
                nextWordWidthChunks = nextWord.blocked ? 0 : getParameterPackValue<constants::chunksPerWord(Ws)...>(nextIndex);
                nextLastChunkBytes = getParameterPackValue<
                    static_cast<int>((Ws / 8 - 1) % constants::CHUNK_SIZE_BYTES + 1)...
                >(nextIndex);
                nextWordValid = true;
            }


            /* Select a word, one per call, and place it into the beat being filled, payload included.
            A beat is completed after one or several calls. */
            _planned_beat_t planBeat(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams
            ) {
                static wordchunk_index wordWidthChunks;
                static valid_bytes_t lastChunkBytes;
                static _planned_beat_t planned;

                // The beat finished in the previous call was returned then and is emitted from the caller's
                // copy, so this call starts the next beat
                if (planned.isDone) {
                    planned.isDone = false;
                    planned.isHeader = false;
                }

                // The first beat of a frame starts with the L2 header, zero-padded to whole chunks, and the LSP
                // header. The entries start behind them.
                if (isInitialBeat) {
                    // currentChunk already points behind the headers, so the layout below does not wait for this
                    insertInitialBeatHeaders(planned);
                    isInitialBeat = false;
                }

                // Take the new word from the prefetch registers. Without one there is nothing to place: the
                // previous word is done.
                if (chunkInWord == 0) {
                    if (!nextWordValid) {
                        return planned;
                    }
                    bufferedWord = nextWord;
                    wordWidthChunks = nextWordWidthChunks;
                    lastChunkBytes = nextLastChunkBytes;
                    index = nextIndex;
                    nextWordValid = false; // prefetchWord refills it in the same call
                }

                // Determine the last chunk to write in this beat for this word
                const chunk_index free = constants::CHUNKS_PER_BEAT - currentChunk;
                const wordchunk_index remainingInWord = wordWidthChunks - chunkInWord;
                const bool fitsInBeat = remainingInWord + 1 <= free;
                chunk_index endChunk = fitsInBeat ? chunk_index(currentChunk + 1 + remainingInWord) : chunk_index(constants::CHUNKS_PER_BEAT);

                // Segment header of this word's part in this beat. Only the segment that ends the word has a
                // partial last chunk; a BLOCKED report has no payload and writes 0.
                segment_t segment;
                segment.stream = index;
                segment.chunks = endChunk - currentChunk - 1;
                segment.validBytesLastChunk = bufferedWord.blocked
                    ? valid_bytes_t(0)
                    : (fitsInBeat ? lastChunkBytes : valid_bytes_t(constants::CHUNK_SIZE_BYTES));
                segment._reserved = 0;

                // Reserve the required chunks in the beat
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    // If BLOCKED: Only the first chunk
                    // If DATA: As many chunks as the word is wide
                    if (i >= currentChunk && i < endChunk) {
                        planned.selectedStreams[i] = index;
                        if (i == currentChunk) {
                            planned.chunkType[i] = ChunkType::DATA_HEADER;
                            planned.preparedChunks[i] = segment.packHeader();
                        } else {
                            planned.chunkType[i] = ChunkType::DATA_SEGMENT;
                        }

                        // Already prepare the correct data
                        if (i >= currentChunk + 1) {
                            planned.preparedChunks[i] = bufferedWord.chunk(chunkInWord + i - currentChunk - 1);
                        }
                    }
                }

                // Add the offset
                chunkInWord += endChunk - currentChunk - 1; // -1 because of the header. Always subtracted because a word requires a header in every beat
                totalChunks += endChunk - currentChunk;
                currentChunk += endChunk - currentChunk;

                // Select next word if we are done
                if (chunkInWord == wordWidthChunks) {
                    chunkInWord = 0;
                }

                // a) Insert filler if only one chunk is left - we always need atleast 2: header + payload
                // b) End the beat normally
                if (currentChunk == constants::CHUNKS_PER_BEAT - 1) {
                    planned.preparedChunks[currentChunk] = messages::fillerHeader();
                    planned.chunkType[currentChunk] = ChunkType::FILLER_HEADER;
                    planned.isDone = true;
                    totalChunks++;
                    currentChunk = 0;
                } else if (currentChunk == constants::CHUNKS_PER_BEAT) {
                    planned.isDone = true;
                    currentChunk = 0;
                }
                return planned;
            }

            /* Check if a beat is complete, and if so emit it out the given stream. Otherwise does nothing. */
            void emitBeat(payload_chunks_t payloadChunks, bool closesFrame, hls::stream<planned_beat_t> &outBeats) {
                if (planned.isDone) {
                    ap_uint<constants::BEAT_WIDTH> data;
                    for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                        #pragma HLS unroll
                        data.range((i+1)*constants::CHUNK_SIZE_BITS - 1, i*constants::CHUNK_SIZE_BITS) = planned.preparedChunks[i];
                    }
                    outBeats.write(planned_beat_t{data, planned.isHeader, closesFrame, payloadChunks});
                }
            }

            /* Close a frame: latch and reset the chunk counter, initialize currentChunk for the next beat,
            set isInitialBeat and advance the FSN. Only acts if the beat is done, so that nothing in the
            middle of a beat is lost. */
            bool closeFrame(_planned_beat_t &planned, hls::stream<ap_uint<1>> &soonFree) {
                if (!planned.isDone) {
                    return false;
                }
                ap_uint<1> free;
                const bool closeNow = soonFree.read_nb(free) && free;
                // TODO: MAX_BEATS_PER_FRAME also considers headers. Need "effective" beats per frame
                const bool frameFull = totalChunks >= constants::CHUNKS_PER_BEAT * constants::MAX_BEATS_PER_FRAME;
                if (closeNow || frameFull) {
                    closedFrameChunks = totalChunks;
                    totalChunks = 0;
                    currentChunk = L2Chunks + 1;
                    isInitialBeat = true;
                    currentFSN++; // read by insertInitialBeatHeaders in the next call
                    return true;
                }
                return false;
            }

            void run(
                hls::stream<chunked_word_t<constants::chunksPerWord(Ws), constants::CHUNK_SIZE_BITS>>&... inStreams,
                hls::stream<ap_uint<1>> &soonFree,
                hls::stream<ap_uint<clog2(1 + BufferDepth)>> &beatsFreed,
                hls::stream<planned_beat_t> &outBeats
            ) {
                #pragma HLS pipeline II=1

                // Emit a new beat if done
                emitBeat(closedFrameChunks, closesFrame, outBeats);

                // Plan the new beat
                planned = planBeat(inStreams...);

                // Close frame
                closesFrame = closeFrame(planned, soonFree);

                // Fetch word for next cycle
                prefetchWord(inStreams...);
            }

        };
    }
}
#endif
