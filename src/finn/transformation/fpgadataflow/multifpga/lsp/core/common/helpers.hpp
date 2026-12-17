// Hardware helpers of the LSP kernels: byte order conversion, bit packing of wire formats and serial
// number comparison. The compile time helpers are in comptime.hpp.
#ifndef LSP_HELPERS_HPP
#define LSP_HELPERS_HPP

#include "constants.hpp"
#include <ap_int.h>
#include <cassert>
#include <hls_stream.h>
#include <type_traits>
#include <utility>

namespace lsp {

    using MAC = ap_uint<lsp::constants::MAC_WIDTH>;

    namespace debug {
        /** A debug struct that can be switched on at comptime. */
        template<bool Debug> struct lsp_stat_counters_t;
        template <> struct lsp_stat_counters_t<true> {
            void countZeroChunkSegment() {
                zeroChunkSegments++;
            }

            private:
            ap_uint<64> zeroChunkSegments = 0;
        };
        template <> struct lsp_stat_counters_t<false> {
            void countZeroChunkSegment() {}
        };
    }

    namespace helpers {
        /** Offset of a data segment within a beat, in whole chunks. Prefer it over a bit offset whenever
        * segments are chunk aligned: aligning by it costs an 8:1 mux instead of a full barrel shifter.
        * Pass it as `chunk_offset_t{n}`: a plain `{n}` selects the bit offset overloads. */
        struct chunk_offset_t {
            ap_uint<clog2(constants::CHUNKS_PER_BEAT + 1)> index;
        };

        /** Implementation of getParameterPackValue: one compare per element, only the matching one
        selects its value. */
        template<int... Ws, size_t... Is>
        int _getParameterPackValue(size_t index, std::index_sequence<Is...>) {
            #pragma HLS inline
            int value = 0;
            int expanded[] = {0, (index == Is ? (value = Ws, 0) : 0)...};
            (void) expanded;
            return value;
        }

        /** Get the value of the index-th parameter pack element, or 0 if no element has that index.
        In hardware a multiplexer, not an array: HLS implements an array read at a runtime index as a
        ROM, whose read latency delays every register written from the result by one cycle. */
        template<int... Ws>
        int getParameterPackValue(size_t index) {
            #pragma HLS inline
            return _getParameterPackValue<Ws...>(index, std::make_index_sequence<sizeof...(Ws)>{});
        }



        /* Return whether the given number is a power of 2. */
        constexpr bool isPow2(unsigned t) {
            return t != 0 && (t & (t-1)) == 0;
        }

        /* Create a mask from the values. No checks are run to catch invalid values.
        Example:
        makeMask<3>(2, 1) == 0b110
        */
        template<int W>
        ap_uint<W> makeMask(const int bits, const int offset) {
            #pragma HLS inline
            return ap_uint<W>(((ap_uint<W+1>(1) << bits) - 1) << offset);
        }

        /** Chunk `index` of `value`, chunk 0 in the lowest bits. Returns the range proxy of `value`,
        * so the chunk can also be assigned: `chunk(data, i) = record.pack()`. */
        template<int ChunkWidth = constants::CHUNK_SIZE_BITS, int W>
        auto chunk(ap_uint<W> &value, int index) -> decltype(value.range(0, 0)) {
            #pragma HLS inline
            return value.range((index + 1) * ChunkWidth - 1, index * ChunkWidth);
        }

        /** Chunk `index` of `value`, chunk 0 in the lowest bits, as a copy. */
        template<int ChunkWidth = constants::CHUNK_SIZE_BITS, int W>
        ap_uint<ChunkWidth> chunk(const ap_uint<W> &value, int index) {
            #pragma HLS inline
            return value.range((index + 1) * ChunkWidth - 1, index * ChunkWidth);
        }

        /* Convert a flat ap_uint into chunks of the given size. */
        template<int ChunkWidth, int BeatWidth>
        void intoChunks(const ap_uint<BeatWidth> &in, ap_uint<ChunkWidth> (&out)[BeatWidth/ChunkWidth]) {
            #pragma HLS inline
            for (int i = 0; i < BeatWidth/ChunkWidth; i++) {
                #pragma HLS unroll
                out[i] = chunk<ChunkWidth>(in, i);
            }
        }

        /* Join chunks into a flat ap_uint, chunk 0 in the lowest bits. Inverse of intoChunks. */
        template<int ChunkWidth, int Chunks>
        ap_uint<ChunkWidth * Chunks> fromChunks(const ap_uint<ChunkWidth> (&in)[Chunks]) {
            #pragma HLS inline
            ap_uint<ChunkWidth * Chunks> out;
            for (int i = 0; i < Chunks; i++) {
                #pragma HLS unroll
                chunk<ChunkWidth>(out, i) = in[i];
            }
            return out;
        }

        /** Keep `value` at the last value written to `stream`: take a new one if there is one, keep the
        old one otherwise. For signals whose writer only writes when they change. */
        template<typename T>
        void updateFromStream(hls::stream<T>& stream, T& value) {
            #pragma HLS inline
            T newValue;
            if (stream.read_nb(newValue)) {
                value = newValue;
            }
        }

        /** Produce the prefix sum for the given valid indices.
        Example:
        For valids:     0, 1, 1, 0, 1, 0
        this returns:   0, 0, 1, 2, 2, 3
        */
        template<int ArrayLength, int IndexWidth>
        void makePrefixIndexSum(const ap_uint<ArrayLength> &sparseValids, ap_uint<IndexWidth> (&out)[ArrayLength]) {
            static_assert(IndexWidth == clog2(1 + ArrayLength), "Unexpected index width for prefix sum.");
            ap_uint<IndexWidth> data[ArrayLength];
            #pragma HLS array_partition variable=data complete
            for (int i = 0; i < ArrayLength; i++) {
                #pragma HLS unroll
                data[i] = sparseValids[i];
            }

            for (int d = 1; d < ArrayLength; d *= 2) {
                #pragma HLS unroll
                for (int i = 0; i < ArrayLength; i++) {
                    #pragma HLS unroll
                    // Right side of the block adds the last left element to each number
                    if ((i/d) % 2 == 1) {
                        data[i] += data[(i/d) * d - 1];
                    }
                }
            }

            for (int i = 1; i < ArrayLength; i++) {
                #pragma HLS unroll
                out[i] = data[i-1];
            }
            out[0] = 0;
        }



        /** Scatter/compact onto "out". Requires "out" to be used with pragma array_partition for separate BRAM access.
        The k-th valid chunk goes to out[(bankOffset + k) % Banks]; all other banks of "out" are set to 0.
        Bit i of "writeEnable" is set if bank i received a chunk: only write those banks, the others hold zeros.
        */
        template<int W, int Banks>
        void scatter(
            const ap_uint<W> (&data)[Banks],
            const ap_uint<Banks> &valids,
            ap_uint<W> (&out)[Banks],
            ap_uint<Banks> &writeEnable,
            const ap_uint<clog2(1+Banks)> bankOffset = 0
        ) {
            ap_uint<clog2(1 + Banks)> prefix[Banks] = {};
            makePrefixIndexSum(valids, prefix);
            for (int i = 0; i < Banks; i++) {
                #pragma HLS unroll
                // Which valid chunk goes to bank i. Only the destination is rotated, so the source
                // indices stay constant and need no runtime multiplexers
                ap_uint<clog2(1 + Banks)> slot = (i + Banks - bankOffset) % Banks;
                ap_uint<W> selected = 0;
                bool received = false;
                for (int j = 0; j < Banks; j++) {
                    #pragma HLS unroll
                    if (valids[j] && prefix[j] == slot) {
                        selected |= data[j];
                        received = true;
                    }
                }
                out[i] = selected;
                writeEnable[i] = received;
            }
        }


        /** FIFO in front of an output stream that keeps II=1 with backpressure, for producers whose data is
        ready only some stages after they decide to produce it (e.g. behind a BRAM read): reserve() at the
        decision, push() later. Depth must cover that pipeline depth, otherwise throughput drops. */
// Storage of the skid buffer FIFO: 0 = HLS chooses (impl=auto), 1 = LUTRAM, 2 = SRL. Set it with
// -DLSP_SKID_BUFFER_STORAGE=<number> (the CMake build: see CMakeLists.txt, an HLS build: the -cflags of
// its source files)
#ifndef LSP_SKID_BUFFER_STORAGE
#define LSP_SKID_BUFFER_STORAGE 0
#endif
#if LSP_SKID_BUFFER_STORAGE < 0 || LSP_SKID_BUFFER_STORAGE > 2
#error "LSP_SKID_BUFFER_STORAGE must be 0 (HLS chooses), 1 (LUTRAM) or 2 (SRL)"
#endif
        template<int Width, typename T, int Depth>
        struct skid_buffer_t {
            static_assert(
                std::is_same<T, ap_int<Width>>::value || std::is_same<T, ap_uint<Width>>::value,
                "skid_buffer_t can only hold arbitrary precision integers (ap_int / ap_uint)"
            );
            static_assert(Depth >= 2, "Depth must be at least 2 (one buffer space, one in flight)");

            static constexpr int CounterBits = clog2(Depth + 1) + 1;
            // Entries reserved so far (in flight between reserve() and push(), stored, or released)
            ap_uint<CounterBits> reserved = 0;
            // Entries taken out of the FIFO so far
            ap_uint<CounterBits> released = 0;
            hls::stream<T, Depth> fifo;
            // The next value to send, taken out of the FIFO in an earlier call
            T head;
            bool headValid = false;

            /** Write into output stream, only if it has space. Does not block. */
            void tryPop(hls::stream<T> &out) {
#if LSP_SKID_BUFFER_STORAGE == 1
#pragma HLS bind_storage variable=fifo type=fifo impl=lutram
#elif LSP_SKID_BUFFER_STORAGE == 2
#pragma HLS bind_storage variable=fifo type=fifo impl=srl
#endif
                if (headValid && out.write_nb(head)) {
                    headValid = false;
                }
                if (!headValid && fifo.read_nb(head)) {
                    headValid = true;
                    released++;
                }
            }

            /** Return whether an entry can be reserved. Call it before tryPop() in the same call, so that it
            does not wait for that call's release. */
            bool canReserve() {
                // An old value of "released" only underestimates the free space
#pragma HLS dependence variable=released type=inter dependent=false
                return ap_uint<CounterBits>(reserved - released) < Depth;
            }

            /** Reserve an entry for a later push(). Check canReserve() first. */
            void reserve() {
                reserved++;
            }

            /** Store a value into an entry reserved before with reserve(). */
            void push(T value) {
                fifo.write(value);
            }
        };


        /** Round robin selector/priority encoder. Searches and returns index of the first valid stream. Manually
        advance using advancePast() if the stream could be used successfully. Keeps state across calls.

        Usage:
        `round_robin_selector_t<2> sel;`
        `auto chosen = sel.select(s0, s1);`
        `sel.advancePast(chosen);`
        ...
        */
        template<size_t N>
        struct round_robin_selector_t {
          private:
            static constexpr int INDEX_WIDTH = clog2(N + 1);
            ap_uint<INDEX_WIDTH> index = 0;

          public:
            using index_t = ap_uint<INDEX_WIDTH>;

          private:

            ap_uint<INDEX_WIDTH> _select(ap_uint<N> valids) {
                // Return faulty value if no index is valid
                if (valids == 0) {
                    return N;
                }

                // From right pick the lowest (implicitly) valid thats larger than index
                ap_uint<INDEX_WIDTH> lower = 0, upper = 0;
                bool foundUpper = false;
                for (int i = N - 1; i >= 0; --i) {
                    #pragma HLS unroll
                    if (valids[i]) {
                        lower = i;
                        if (i >= index) {
                            upper = i;
                            foundUpper = true;
                        }
                    }
                }

                // Set index to 1 after the selected field
                return foundUpper ? upper : lower;
            }

          public:
            template<typename... Es>
            ap_uint<INDEX_WIDTH> select(hls::stream<Es>&... streams) {
                // Get an array of all valid streams and only consider these
                bool _valids[N] = {!streams.empty()...};
                ap_uint<N> valids = 0;

                // Transfer into ap_uint
                for (unsigned i = 0; i < N; ++i) {
                    #pragma HLS unroll
                    valids[i] = _valids[i];
                }
                return _select(valids);
            }

            template<typename T>
            ap_uint<INDEX_WIDTH> select(hls::stream<T> (&streams)[N]) {
                ap_uint<N> valids = 0;
                // Transfer into ap_uint
                for (unsigned i = 0; i < N; ++i) {
                    #pragma HLS unroll
                    valids[i] = !streams[i].empty();
                }
                return _select(valids);
            }

            void advancePast(ap_uint<INDEX_WIDTH> target) {
                index = (target == N - 1) ? ap_uint<INDEX_WIDTH>(0) : ap_uint<INDEX_WIDTH>(target + 1);
            }

        };

        /** Selector over no streams, e.g. for a top without receiver or without sender connections.
        select() always returns 0, the value N for "no stream selected". */
        template<>
        struct round_robin_selector_t<0> {
            using index_t = ap_uint<1>;

            template<typename... Es>
            index_t select(hls::stream<Es>&... streams) {
                #pragma HLS inline
                static_assert(sizeof...(Es) == 0, "A selector over no streams takes no streams");
                return 0;
            }

            void advancePast(index_t) {}
        };

        /** Implementation of writeStreamAt: one write per stream, only the matching one enabled. */
        template<typename T, typename... Ts, size_t... Is>
        void _writeStreamAt(unsigned index, const T& value, std::index_sequence<Is...>, hls::stream<Ts>&... streams) {
            #pragma HLS inline
            // Same expansion as in _readStreamAt
            int expanded[] = {0, (index == Is ? ((void) streams.write(value), 0) : 0)...};
            (void) expanded;
        }

        /** Write `value` to the stream at runtime position `index`. If no stream has that index (e.g.
        index == sizeof...(streams)), nothing is written. Blocking. */
        template<typename T, typename... Ts>
        void writeStreamAt(unsigned index, const T& value, hls::stream<Ts>&... streams) {
            #pragma HLS inline
            _writeStreamAt(index, value, std::make_index_sequence<sizeof...(Ts)>{}, streams...);
        }

        /** Write `value` to every stream. Blocking. */
        template<typename T, typename... Ts>
        void writeAll(const T& value, hls::stream<Ts>&... streams) {
            #pragma HLS inline
            int expanded[] = {0, ((void) streams.write(value), 0)...};
            (void) expanded;
        }

        template <int W>
        ap_uint<clog2(W + 1)> popcount(const ap_uint<W>& x) {
#pragma HLS inline
            ap_uint<clog2(W + 1)> count = 0;
            for (int i = 0; i < W; ++i) {
#pragma HLS UNROLL
                count += x[i];
            }
            return count;
        }

        /** Reverse the byte order of `value`. Converts a multi-byte field between wire order (most
        * significant byte first, so in the lowest bits of an AXI Stream beat) and its numeric value,
        * in both directions. Pure wiring in hardware. */
        template<int W>
        ap_uint<W> swapBytes(const ap_uint<W>& value) {
            static_assert(W % 8 == 0, "Only whole bytes can be swapped");
            ap_uint<W> result;
            for (int i = 0; i < W / 8; ++i) {
                #pragma HLS unroll
                result.range(8 * i + 7, 8 * i) = value.range(W - 8 * i - 1, W - 8 * i - 8);
            }
            return result;
        }

        /** `swapBytes` of a slice such as `value.range(95, 48)`. A slice's width is only known at
        * runtime, so the field width W must be given explicitly: `swapBytes<48>(beat.range(95, 48))`.
        * Checks in csim that the slice is W bits wide. */
        template<int W, int PW, bool S>
        ap_uint<W> swapBytes(const ap_range_ref<PW, S>& value) {
#ifndef __SYNTHESIS__
            assert(value.length() == W && "Slice width does not match the field width W");
#endif
            return swapBytes<W>(ap_uint<W>(value));
        }

        /** Return bits upper..lower of `value` byte swapped, as a W-bit field. W must be given
        * explicitly: `swapBytes<48>(beat, 95, 48)`. */
        template<int W, int VW>
        ap_uint<W> swapBytes(const ap_uint<VW>& value, int upper, int lower) {
            return swapBytes<W>(value.range(upper, lower));
        }

        /** Base case of `packFrom`: nothing left to pack. */
        template<int BW, int Offset>
        void packFrom(ap_uint<BW>&) {}

        /** Pack the given data into `result`, starting at bit `Offset`. The first argument goes into
        * the lowest bits, each following one directly above the previous. */
        template<int BW, int Offset, int W, int... Ws>
        void packFrom(ap_uint<BW>& result, const ap_uint<W>& data, const ap_uint<Ws>&... datas) {
            static_assert(Offset + W <= BW, "Packed data exceeds the target width");
            result.range(Offset + W - 1, Offset) = data;
            packFrom<BW, Offset + W>(result, datas...);
        }

        /** Base case of `unpackFrom`: nothing left to unpack. */
        template<int BW, int Offset>
        void unpackFrom(const ap_uint<BW>&) {}

        /** Unpack `source`, starting at bit `Offset`, into the given data. Inverse of `packFrom`: the
        * first argument is read from the lowest bits, each following one directly above the previous. */
        template<int BW, int Offset, int W, int... Ws>
        void unpackFrom(const ap_uint<BW>& source, ap_uint<W>& data, ap_uint<Ws>&... datas) {
            static_assert(Offset + W <= BW, "Unpacked data exceeds the source width");
            data = source.range(Offset + W - 1, Offset);
            unpackFrom<BW, Offset + W>(source, datas...);
        }

        /** Serial-number comparison for wrapping FSNs and credit counters: true if
        * `a` is before `b`, i.e. 0 < (b - a) mod 2^W < 2^(W-1). */
        template<int W>
        bool serialBefore(const ap_uint<W>& a, const ap_uint<W>& b) {
            const ap_uint<W> difference = b - a;
            return difference != 0 && !difference[W - 1];
        }


        /* Synthesizeable version of a tuple: std::tuple cannot be disaggregated in hardware.*/
        template<typename... Ts>
        struct tuple_t;

        template<typename HeadT>
        struct tuple_t<HeadT> {
            HeadT head;

            template<size_t Index, typename std::enable_if<Index == 0, int>::type = 0>
            auto& get() {
                #pragma HLS inline
                return head;
            }

            template<size_t Index, typename T>
            void set(const T& value) {
                #pragma HLS inline
                get<Index>() = value;
            }
        };

        template<typename HeadT, typename NextT, typename... Ts>
        struct tuple_t<HeadT, NextT, Ts...> {
            HeadT head;
            tuple_t<NextT, Ts...> tail;

            template<size_t Index, typename std::enable_if<Index == 0, int>::type = 0>
            auto& get() {
                #pragma HLS inline
                return head;
            }

            template<size_t Index, typename std::enable_if<Index != 0, int>::type = 0>
            auto& get() {
                #pragma HLS inline
                return tail.template get<Index-1>();
            }

            template<size_t Index, typename T>
            void set(const T& value) {
                #pragma HLS inline
                get<Index>() = value;
            }
        };


        /** Implementation of visitTuple: one call of `f` per element, only the matching one enabled. */
        template<typename Tuple, typename F, typename R, size_t... Is>
        R _visitTuple(Tuple& tuple, unsigned index, F& f, R result, std::index_sequence<Is...>) {
            #pragma HLS inline
            // C++14 replacement for a fold expression: checks every element index in order. The cast
            // to void is needed because ap_int overloads the comma operator as concatenation
            int expanded[] = {0, (index == Is ? ((void) (result = f(tuple.template get<Is>())), 0) : 0)...};
            (void) expanded;
            return result;
        }

        /** Call `f` with the tuple element at runtime position `index` and return its result, or
        `fallback` if no element has that index. Every element can have its own type, so a runtime
        index cannot return a reference; `f` is a generic lambda instead. It must compile for every
        element type, and its result must convert to the type of `fallback`.
        In hardware every element gets its own copy of `f`, only the matching one enabled: no
        multiplexer in front of the elements, one behind them for the result. */
        template<typename... Ts, typename F, typename R>
        R visitTuple(tuple_t<Ts...>& tuple, unsigned index, F f, R fallback) {
            #pragma HLS inline
            return _visitTuple(tuple, index, f, fallback, std::index_sequence_for<Ts...>{});
        }

        /** Implementation of readStreamAt: one read per stream, only the matching one enabled. */
        template<typename R, typename... Ts, size_t... Is>
        R _readStreamAt(unsigned index, std::index_sequence<Is...>, hls::stream<Ts>&... streams) {
            #pragma HLS inline
            R result = R();
            // Same expansion as in _visitTuple, including the cast to void against ap_int's comma operator
            int expanded[] = {0, (index == Is ? ((void) (result = streams.read()), 0) : 0)...};
            (void) expanded;
            return result;
        }

        /** Read one value from the stream at runtime position `index` and assign it to an R, which
        must take every stream's type, e.g. ap_uint of the widest stream (zero extended). Blocking:
        check that this stream is not empty first. If no stream has that index, nothing is read and a
        default constructed R is returned. */
        template<typename R, typename... Ts>
        R readStreamAt(unsigned index, hls::stream<Ts>&... streams) {
            #pragma HLS inline
            return _readStreamAt<R>(index, std::make_index_sequence<sizeof...(Ts)>{}, streams...);
        }
    }

    /** The peers of a node: peer I has the I-th MAC address, and I is its connection index. The single
    * source of this mapping, so that every block that handles several peers (e.g. the RX manager
    * dispatching by source MAC, the CTRL controller addressing a connection's peer) agrees on it. */
    template<uint64_t... MACs>
    struct mac_index_lookup_t {
        static constexpr size_t N = sizeof...(MACs);
        static_assert(N > 0, "At least one peer MAC address is required");
        static_assert(
            helpers::maxOf<MACs...>() < (1ULL << MAC::width),
            "Every peer MAC address must fit into 48 bits"
        );
        static_assert(helpers::allDistinct<MACs...>(), "Peer MAC addresses must be distinct");

        // Connection index; the value N marks an unknown MAC address
        using index_t = ap_uint<clog2(N + 1)>;
        static constexpr size_t INVALID_INDEX = N;

        /** Return the connection index of the given MAC address, or INVALID_INDEX if it is unknown. */
        static index_t getIndexFromMAC(const MAC& mac) {
            #pragma HLS inline
            static constexpr uint64_t lookupTable[N] = {MACs...};
            index_t idx = INVALID_INDEX;
            for (size_t i = 0; i < N; i++) {
                #pragma HLS unroll
                if (mac == lookupTable[i]) {
                    idx = i;
                }
            }
            return idx;
        }

        /** Return whether the given MAC address belongs to a peer. */
        static bool isKnownMAC(const MAC& mac) {
            #pragma HLS inline
            return getIndexFromMAC(mac) != INVALID_INDEX;
        }

        /** Return the MAC address of the peer with the given connection index (idx < N). */
        static MAC getMACFromIndex(const index_t& idx) {
            #pragma HLS inline
            static constexpr uint64_t lookupTable[N] = {MACs...};
            MAC mac = 0;
            for (size_t i = 0; i < N; i++) {
                #pragma HLS unroll
                if (idx == i) {
                    mac = lookupTable[i];
                }
            }
            return mac;
        }
    };

    /** No peers, e.g. for a top without receiver or without sender connections: every MAC address is
    unknown. */
    template<>
    struct mac_index_lookup_t<> {
        static constexpr size_t N = 0;
        using index_t = ap_uint<1>;
        static constexpr size_t INVALID_INDEX = 0;

        static index_t getIndexFromMAC(const MAC&) {
            #pragma HLS inline
            return INVALID_INDEX;
        }

        static bool isKnownMAC(const MAC&) {
            #pragma HLS inline
            return false;
        }
    };
}

#endif  // LSP_HELPERS_HPP
