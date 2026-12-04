#ifndef LSP_RECEIVER_RING_BUFFER_HPP
#define LSP_RECEIVER_RING_BUFFER_HPP
#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <algorithm>

#include "comptime.hpp"
#include "constants.hpp"
#include "common.hpp"
#include "helpers.hpp"

namespace lsp {
    namespace receiver {
        namespace ring_buffer {
            using namespace messages;

            template<int StreamWidth, size_t WordDepth, int WritePipelineDelay>
            struct stream_ring_buffer_t {
                static constexpr int ChunkWidth = constants::CHUNK_SIZE_BITS;
                static constexpr int WordChunks = (StreamWidth + ChunkWidth - 1) / ChunkWidth;
                static constexpr int Banks = constants::CHUNKS_PER_BEAT;
                static constexpr int Depth = WordDepth * WordChunks;
                static constexpr int Slots = (Depth + Banks - 1) / Banks;
                static constexpr int BankBits = clog2(1 + Banks);
                static constexpr int SlotBits = clog2(1 + Slots);
                static constexpr int ChunksPerWord = (StreamWidth + constants::CHUNK_SIZE_BITS - 1) / constants::CHUNK_SIZE_BITS;

                // We separate a word into pieces, each <Banks> chunks long, because one
                // word may span several reads/calls to pop(). (E.g. 8 banks each 1 chunk, but a wordwidth of 10 chunks).
                // This is the number of pieces:
                static constexpr int Pieces = (ChunksPerWord + Banks - 1) / Banks;

                // This is the number of chunks in the last piece
                static constexpr int LastPieceChunks = ChunksPerWord - (Pieces - 1) * Banks;
                static_assert(
                    WritePipelineDelay > 2,
                    "Pipeline delay must be larger than BRAM access latency and pipeline delay (at least >2)"
                );

                // Main buffer memory
                ap_uint<ChunkWidth> buffer[Banks][Slots];

                // Write pointers, moved independently of the read side
                ap_uint<BankBits> bankWritePointer = 0;
                ap_uint<SlotBits> slotWritePointer = 0;

                // Read pointers, moved independently of the write side
                ap_uint<BankBits> bankReadPointer = 0;
                ap_uint<SlotBits> slotReadPointer = 0;

                // Registers to keep track of the depth/usage of the buffer
                // Independently used by store/read sides of the buffer
                static constexpr int CountBits = clog2(2 * Depth + 1);
                ap_uint<CountBits> written = 0;
                ap_uint<CountBits> read = 0;

                // Delayed values to create register stages - read side needs to know "written"
                // and uses a delayed version: buffer has (via pragma) declared no inter loop dependencies,
                // so this delay is needed so that we don't accidentally read values that are outdated
                // or haven't been written yet.
                ap_uint<CountBits> writtenDelayed[WritePipelineDelay] = {};

                // Credit bookkeeping
                ap_uint<constants::CREDIT_LIMIT_WIDTH> creditLimit = WordDepth;
                ap_uint<constants::CREDIT_LIMIT_WIDTH> lastCreditLimitSent = WordDepth;

                // Counter of the current piece (part of the assembled word to be put on the outgoing stream)
                ap_uint<clog2(Pieces + 1)> pieceCounter = 0;

                // Gets assembled over multiple pop() calls
                ap_uint<StreamWidth> assembled = 0;

                // Words between the BRAM read and the output stream. Covers the pipeline depth from the read
                // decision to the push, so that a word can be read every call
                static constexpr int SkidDepth = 12;

                // Type determined by LSP_SKID_BUFFER_STORAGE (0 auto, 1 lutram, 2 srl)
                helpers::skid_buffer_t<StreamWidth, ap_uint<StreamWidth>, SkidDepth> skid;


            public:

                /* Shift the "written" value one to the left. Read new value on the right. */
                void stepWrittenDelayed() {
                    for (int i = WritePipelineDelay - 1; i > 0; i--) {
                        writtenDelayed[i] = writtenDelayed[i - 1];
                    }
                    writtenDelayed[0] = written;
                }

                /*
                Write the data into the buffer. The buffer can receive at most <Banks> chunks per beat.
                `temp` holds the chunks already gathered to the front (helpers::scatter with bank offset 0),
                `writeEnable` marks them (the first `count` banks), `count` is their number. This call only
                rotates them by bankWritePointer, stores them and advances the pointers.
                This does _not_ check for capacity. This is done via the credit system. In a functioning implementation,
                there are no writes scheduled in case that no credit is available.
                */
                void write(
                    const ap_uint<ChunkWidth> (&temp)[Banks],
                    const ap_uint<Banks> &writeEnable,
                    ap_uint<clog2(1 + Banks)> count
                ) {
#pragma HLS array_partition dim=1 variable=buffer complete
#pragma HLS bind_storage variable=buffer type=ram_s2p impl=bram
                    ap_uint<SlotBits> slot = slotWritePointer;
                    ap_uint<SlotBits> nextSlot = slotWritePointer + 1;
                    if (nextSlot >= Slots) {
                        nextSlot -= Slots;
                    }
                    for (int i = 0; i < Banks; i++) {
#pragma HLS unroll
                        ap_uint<clog2(1 + Banks)> bank = (i + Banks - bankWritePointer) % Banks;
                        if (writeEnable[bank]) {
                            buffer[i][i < bankWritePointer ? nextSlot : slot] = temp[bank];
                        }
                    }
                    slotWritePointer += (bankWritePointer + count) / Banks;
                    bankWritePointer = (bankWritePointer + count) % Banks;
                    written += count;
                    if (slotWritePointer >= Slots) {
                        slotWritePointer -= Slots;
                    }
                }


                /**
                Try to pop data into the output stream.
                1. Fetch at most <Banks> chunks from the buffer and store them in registers.
                2. Slice and move the fetched chunks into one word register. Because the fetched values are
                    in registers instead of BRAM, II=1 is possible (multiple reads on one registers are almost free).
                3. Push the data into a skid buffer. Since reserving space in the skidbuffer and writing are unrelated ops,
                    HLS doesnt see a dependency there (reserve space before writing, instead of checking and then writing if free).
                4. Advance pointers.

                Usage:
                - Call every iteration. If a word is wider than what one beat can contain, this method does not write a word every cycle.

                Performance:
                - If StreamWidth <= EffectiveBeatWidth then full performance (1 stream word / cycle).
                - If StreamWidth is not aligned, there may be performance degradation:
                    - Say Banks = 8 and StreamWidth (in chunks) = 10
                    - Cycle 1: Read 8 chunks (2 left, 8 read, 8 used)
                    - Cycle 2: Read 2 chunks (0 left, 8 read, 2 used)
                    - Cycle 3: Read 8 chunks (2 left, 8 read, 8 used)
                    - ...
                    - When a word-boundary is inside a row, we read the start of the next word,
                        but the start will have to be re-read the next cycle.
                    - This is an open TODO - depending on how this impacts performance in benchmarks.
                */
                void pop(hls::stream<ap_uint<StreamWidth>> &out) {
#pragma HLS dependence variable=buffer type=inter dependent=false
#pragma HLS dependence variable=buffer type=intra dependent=false
                    // Shift the delayed "written" value one step
                    stepWrittenDelayed();

                    // Check before this call's send: otherwise the read decision would wait for the send result
                    const bool skidHasSpace = skid.canReserve();

                    // Send side: forward one word read in an earlier call, if the output has space
                    skid.tryPop(out);

                    // Calculate the two slot indices needed: one call reads at most <Banks> chunks, one per bank, which span at most
                    // two rows. (Sustained, the read rate is limited by the write rate anyway.)
                    ap_uint<SlotBits> slot = slotReadPointer;
                    ap_uint<SlotBits> nextSlot = slotReadPointer + 1;
                    if (nextSlot >= Slots) {
                        nextSlot -= Slots;
                    }

                    /*
                    Read from the buffer, once per bank into a register. This guarantees that every BRAM in the buffer
                    is read at most once, allowing HLS to schedule II=1 here.
                    From:
                    Slot 0: 1 2 3 4
                    Slot 1: 5 6 7 8
                    Reading from Slot0, Bank2, we receive then:
                    fetchedChunks = {5, 6, 3, 4}
                    */
                    ap_uint<ChunkWidth> fetchedChunks[Banks];
#pragma HLS array_partition variable=fetchedChunks complete
                    for (int b = 0; b < Banks; b++) {
#pragma HLS unroll
                        fetchedChunks[b] = buffer[b][b < bankReadPointer ? nextSlot : slot];
                    }

                    // We can at max read Banks entries per call. If a word is smaller, we only need to read as much,
                    // if it is larger, we can at best read <Banks> entries per call.
                    const bool lastPiece = pieceCounter == Pieces - 1;
                    const ap_uint<BankBits> chunksToRead = lastPiece ? LastPieceChunks : Banks;

                    // Check if we can read: If pieceCounter != 0, in the past there was enough to read, so there still must be. The other option is that
                    // the buffer contains enough chunks to form an entire word. Either way, we can read.
                    const bool available = pieceCounter != 0 || ap_uint<CountBits>(writtenDelayed[WritePipelineDelay - 1] - read) >= ChunksPerWord;

                    // Start from the pieces read in earlier calls; this call's piece overwrites its own chunks
                    ap_uint<StreamWidth> word = assembled;

                    // Read side: read a word if it is in the buffer and the skid buffer has space reserved for it
                    if (available && (!lastPiece || skidHasSpace)) {
                        if (lastPiece) {
                            skid.reserve();
                        }
                        for (int i = 0; i < ChunksPerWord; i++) {
#pragma HLS unroll
                            // Read the pieceCounter-th section of the word from fetched chunks
                            // I.e.: Run the entire word, and every call of the function pick out a different window/piece of the word
                            if (pieceCounter == i / Banks) {
                                ap_uint<clog2(1 + StreamWidth)> upper =
                                    i == ChunksPerWord - 1
                                    ? StreamWidth - 1
                                    : (i + 1) * constants::CHUNK_SIZE_BITS - 1;

                                // Read from fetched chunks, mux over registers instead of BRAMs -> allows II=1
                                // Inner modulo: i might be larger than Banks, so this gives the offset inside a row
                                // Outer modulo: The bankReadPointer might not start at 0 - so we add it to the index and again modulo,
                                // to arrive at the correct offset in the next slots.
                                // We dont care about slots here, since the write to fetchedChunks already took that into account
                                word.range(upper, i * constants::CHUNK_SIZE_BITS) = fetchedChunks[(bankReadPointer + i % Banks) % Banks];
                            }
                        }

                        // Push and clear if we are at the end of a word
                        if (lastPiece) {
                            skid.push(word);
                            pieceCounter = 0;
                            creditLimit++;
                        } else {
                            // Store for next iteration
                            assembled = word;
                            pieceCounter++;
                        }

                        // Advance all pointers by what was read
                        slotReadPointer += (bankReadPointer + chunksToRead) / Banks;
                        bankReadPointer = (bankReadPointer + chunksToRead) % Banks;
                        read += chunksToRead;
                        if (slotReadPointer >= Slots) {
                            slotReadPointer -= Slots;
                        }
                    }
                }

                /** Return whether a credit limit update is due (if more than half of the buffer was freed.) */
                bool creditLimitUpdateDue() {
                    // Through writing we can change the credit at most by WordDepth, so we only need to consider these bits
                    constexpr int DueBits = clog2(1 + WordDepth);
                    ap_uint<DueBits> changed = ap_uint<DueBits>(creditLimit) - ap_uint<DueBits>(lastCreditLimitSent);
                    return changed >= (WordDepth / 2);
                }

                /** Set internal memory of the last limit sent and return the limit to be sent
                to the sender via a CREDIT update. */
                ap_uint<constants::CREDIT_LIMIT_WIDTH> creditUpdate() {
                    lastCreditLimitSent = creditLimit;
                    return creditLimit;
                }

            };


            /** The stream rings of one connection. WritePipelineDelay is the same for all rings. */
            template<typename Depths, typename Widths, int WritePipelineDelay>
            struct ring_buffers_t;

            template<size_t... Ds, int... Ws, int WritePipelineDelay>
            struct ring_buffers_t<utils::ring_depths_t<Ds...>, utils::stream_widths_t<Ws...>, WritePipelineDelay> {
                helpers::tuple_t<stream_ring_buffer_t<Ws, Ds, WritePipelineDelay>...> rings;

                template<size_t... Is>
                void _write(
                    std::index_sequence<Is...>,
                    const ap_uint<constants::CHUNK_SIZE_BITS> (&chunks)[sizeof...(Ws)][constants::CHUNKS_PER_BEAT],
                    const ap_uint<constants::CHUNKS_PER_BEAT> (&writeEnables)[sizeof...(Ws)],
                    const ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)> (&counts)[sizeof...(Ws)]
                ) {
                    #pragma HLS inline
                    int a[] = {0, ((void) rings.template get<Is>().write(chunks[Is], writeEnables[Is], counts[Is]), 0)...};
                    (void) a;
                }

                /** Per ring I: chunks[I] gathered to the front, writeEnables[I] the banks to write (the
                first counts[I] ones), counts[I] their number. */
                void write(
                    const ap_uint<constants::CHUNK_SIZE_BITS> (&chunks)[sizeof...(Ws)][constants::CHUNKS_PER_BEAT],
                    const ap_uint<constants::CHUNKS_PER_BEAT> (&writeEnables)[sizeof...(Ws)],
                    const ap_uint<clog2(1 + constants::CHUNKS_PER_BEAT)> (&counts)[sizeof...(Ws)]
                ) {
                    #pragma HLS inline
                    _write(std::make_index_sequence<sizeof...(Ws)>(), chunks, writeEnables, counts);
                }

                /** Return whether a credit update is due for this ring. */
                bool creditUpdateDue(unsigned index) {
                    #pragma HLS inline
                    return helpers::visitTuple(rings, index, [](auto& ring) { return ring.creditLimitUpdateDue(); }, false);
                }

                /** Execute a credit update on the given ring */
                ap_uint<constants::CREDIT_LIMIT_WIDTH> creditUpdate(unsigned index) {
                    #pragma HLS inline
                    return helpers::visitTuple(
                        rings, index, [](auto& ring) { return ring.creditUpdate(); },
                        ap_uint<constants::CREDIT_LIMIT_WIDTH>(0)
                    );
                }

                /** Implementation of pop: ring I feeds the I-th stream. */
                template<size_t... Is>
                void _pop(
                    std::index_sequence<Is...>,
                    hls::stream<ap_uint<Ws>>&... streams
                ) {
                    #pragma HLS inline
                    int a[] = {0, ((void) rings.template get<Is>().pop(streams), 0)...};
                    (void) a;
                }

                /** Try to write one word of every ring into its stream: ring I feeds the I-th stream. In
                hardware every ring gets its own copy, all running in parallel. */
                void pop(hls::stream<ap_uint<Ws>>&... streams) {
                    #pragma HLS inline
                    _pop(std::make_index_sequence<sizeof...(Ws)>(), streams...);
                }
            };
        }
    }
}

#endif
