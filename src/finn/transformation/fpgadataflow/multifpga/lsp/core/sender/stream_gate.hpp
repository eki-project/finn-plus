/* Gate the words of one stream by credit. */
#ifndef LSP_STREAM_GATE_HPP
#define LSP_STREAM_GATE_HPP

#include <ap_int.h>
#include <hls_stream.h>
#include "comptime.hpp"
#include "constants.hpp"
#include "helpers.hpp"


namespace lsp {
    namespace sender {
        using namespace helpers;

        /* A stream word, zero-padded to whole chunks. It is only partitioned into chunks here; cutting it
        at beat boundaries is up to the planner and the assembler.

        If `blocked` is set, the data has no meaning. This has the benefit of carrying BLOCKED entries the same
        way as DATA, since they are essentially 0-width data. */
        template<int Chunks, int ChunkWidth>
        struct chunked_word_t {
            ap_uint<Chunks * ChunkWidth> data;
            bool blocked;

            /* Take over the word of a narrower stream, zero extended, so that one register can hold the
            words of streams with different widths. */
            template<int OtherChunks>
            chunked_word_t& operator=(const chunked_word_t<OtherChunks, ChunkWidth>& other) {
                #pragma HLS inline
                static_assert(OtherChunks <= Chunks, "Cannot take over a wider word");
                data = other.data;
                blocked = other.blocked;
                return *this;
            }

            /* Chunk `index` of the word, lowest bits first. A Chunks:1 mux, since chunks are aligned. */
            ap_uint<ChunkWidth> chunk(const ap_uint<clog2(Chunks + 1)> &index) const {
                #pragma HLS inline
                ap_uint<ChunkWidth> result = 0;
                for (int c = 0; c < Chunks; c++) {
                    #pragma HLS unroll
                    result |= (index == c) ? helpers::chunk<ChunkWidth>(data, c) : ap_uint<ChunkWidth>(0);
                }
                return result;
            }
        };

        /* This component does several jobs at once:
        - Credit management: passes a word from the incoming stream only while credit is available
        - Partitioning: zero-pads every word to whole chunks, one word per call
        - Notify if this stream is blocked, repeated at regular intervals while the stall lasts
        */
        template<size_t Connection, int StreamWidth, int ChunkWidth, int InitialCreditLimit, int BlockedRepeatInterval>
        struct stream_gate_t {
            static constexpr int ChunksPerWord = (StreamWidth + ChunkWidth - 1) / ChunkWidth;
            using credit_t = ap_uint<constants::CREDIT_LIMIT_WIDTH>;
            using word_t = chunked_word_t<ChunksPerWord, ChunkWidth>;

            credit_t currentCreditLimit = InitialCreditLimit;
            credit_t usedCredit = 0;

            ap_uint<clog2(1 + BlockedRepeatInterval)> blockedCounter = BlockedRepeatInterval;

            void run(
                hls::stream<ap_uint<StreamWidth>> &stream,
                hls::stream<credit_t> &newCreditLimit,
                hls::stream<word_t> &out,
                hls::stream<bool> &blockedOut
            ) {
                #pragma HLS pipeline II=1
                const bool hasCredit = helpers::serialBefore(usedCredit, currentCreditLimit);

                // One branch per case, so that `out` is written at most once per call
                const bool hasData = !stream.empty();
                if (hasCredit) {
                    blockedCounter = 0; // next stall reports at once

                    // Pass one word per call. Its credit is used up as soon as it is read.
                    if (hasData) {
                        out.write(word_t{stream.read(), false});
                        blockedOut.write(false);
                        usedCredit++;
                    }
                } else if (!hasData) {
                    blockedCounter = 0; // not blocked: next stall reports at once
                } else if (blockedCounter != 0) {
                    blockedCounter--;
                } else if (out.write_nb(word_t{0, true})) {
                    blockedOut.write(true);
                    blockedCounter = BlockedRepeatInterval; // repeat while the stall lasts
                }

                // Only now update credit. Comes last so that there is no dependency to the new read.
                // A late credit update is conservative.
                credit_t newLimit;
                if (newCreditLimit.read_nb(newLimit)) {
                    if (helpers::serialBefore(currentCreditLimit, newLimit)) {
                        currentCreditLimit = newLimit;
                    }
                }
            }
        };

        /* hls::task needs a free function. Every stream gets its own instantiation through Connection and
        Stream, and with it its own gate. */
        template<int Connection, int Stream, int StreamWidth, int InitialCreditLimit, int BlockedRepeatInterval>
        void streamGate(
            hls::stream<ap_uint<StreamWidth>> &stream,
            hls::stream<ap_uint<constants::CREDIT_LIMIT_WIDTH>> &newCreditLimit,
            hls::stream<chunked_word_t<constants::chunksPerWord(StreamWidth), constants::CHUNK_SIZE_BITS>> &out,
            hls::stream<bool> &blockedOut
        ) {
            #pragma HLS pipeline II=1
            static stream_gate_t<
                Connection, StreamWidth, constants::CHUNK_SIZE_BITS, InitialCreditLimit, BlockedRepeatInterval
            > gate;
            gate.run(stream, newCreditLimit, out, blockedOut);
        }
    }
}

#endif
