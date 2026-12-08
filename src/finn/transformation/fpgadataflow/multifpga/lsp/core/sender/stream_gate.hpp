/* Gate and datawidth convert only if credit is available. */
#ifndef LSP_STREAM_GATE_HPP
#define LSP_STREAM_GATE_HPP

#include <ap_int.h>
#include <hls_stream.h>
#include "comptime.hpp"
#include "constants.hpp"
#include "helpers.hpp"


namespace lsp {
    namespace sender {
        template<int ChunkWidth>
        struct beat_chunk_t {
            ap_uint<ChunkWidth> data;
            bool last;
        };

        /* This component does several jobs at once:
        - Notify if this stream is blocked at regular intervals
        - Perform datawidth conversion from StreamWidth to ChunkWidth
        - Credit management: Gates words from the incoming stream until credit is available
        */
        template<size_t Connection, int StreamWidth, int ChunkWidth, int InitialCreditLimit, int BlockedRepeatInterval>
        struct stream_gate_t {
            ap_uint<constants::CREDIT_LIMIT_WIDTH> currentCreditLimit = InitialCreditLimit;
            ap_uint<constants::CREDIT_LIMIT_WIDTH> usedCredit = 0;

            bool wasBlocked = false;
            ap_uint<clog2(1 + BlockedRepeatInterval)> blockedCounter = BlockedRepeatInterval;

            ap_uint<StreamWidth> currentWord;
            ap_uint<clog2(StreamWidth + 1)> storedBits = 0;
            bool hasWord = false;

            void run(
                hls::stream<ap_uint<StreamWidth>> &stream,
                hls::stream<ap_uint<constants::CREDIT_LIMIT_WIDTH>> &newCreditLimit,
                hls::stream<beat_chunk_t<ChunkWidth>> &out,
                hls::stream<ap_uint<1>> &blockedOut
            ) {
                #pragma HLS pipeline II=1
                // Send blocked messages
                const bool isBlocked = !stream.empty() && !hasWord && !helpers::serialBefore(usedCredit, currentCreditLimit);
                if (!isBlocked) {
                    blockedCounter = 0; // next stall reports at once
                } else if (blockedCounter != 0) {
                    blockedCounter--;
                } else if (blockedOut.write_nb(1)) {
                    blockedCounter = BlockedRepeatInterval; // repeat while the stall lasts
                }

                // Send in chunks
                if (hasWord) {
                    if (StreamWidth <= ChunkWidth) {
                        out.write(beat_chunk_t<ChunkWidth>{currentWord.range(StreamWidth - 1, 0), true});
                        hasWord = false;
                        usedCredit++;
                    } else {
                        const ap_uint<clog2(StreamWidth + 1)> bitsLeft = StreamWidth - storedBits;
                        if (bitsLeft <= ChunkWidth) {
                            out.write(beat_chunk_t<ChunkWidth>{currentWord, true});
                            storedBits = 0;
                            hasWord = false;
                            usedCredit++;
                        } else {
                            out.write(beat_chunk_t<ChunkWidth>{currentWord, false});
                            currentWord >>= ChunkWidth;
                            storedBits += ChunkWidth;
                        }
                    }
                }

                // Read new word if we have space and require one
                if (helpers::serialBefore(usedCredit, currentCreditLimit)) {
                    if (!hasWord && !stream.empty()) {
                        currentWord = stream.read();
                        hasWord = true;
                    }
                }

                // Only now update credit. Comes last so that there is no dependency to the new read.
                // A late credit update is conservative.
                ap_uint<constants::CREDIT_LIMIT_WIDTH> newLimit;
                if (newCreditLimit.read_nb(newLimit)) {
                    if (helpers::serialBefore(currentCreditLimit, newLimit)) {
                        currentCreditLimit = newLimit;
                    }
                }
            }
        };
    }
}

#endif
