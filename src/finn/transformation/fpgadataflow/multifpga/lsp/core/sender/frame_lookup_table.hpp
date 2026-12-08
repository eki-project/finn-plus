#ifndef LSP_SENDER_FRAME_LOOKUP_TABLE_HPP
#define LSP_SENDER_FRAME_LOOKUP_TABLE_HPP

#include <ap_int.h>
#include <hls_stream.h>

#include "comptime.hpp"
#include "constants.hpp"
#include "helpers.hpp"
#include "utils.hpp"

namespace lsp {
    namespace sender {
        template<int PosWidth>
        struct frame_entry_t {
            ap_uint<PosWidth> pos;
            beat_count_t beats;
        };

        enum class request_type : unsigned char {
            INSERT,
            DROP,
            READ
        };

        template<int PosWidth>
        struct frame_lookup_table_request_t {
            fsn_t fsn;
            frame_entry_t<PosWidth> entry;
            request_type type;
        };

        template<int Depth>
        struct frame_lookup_table {
            static_assert(helpers::isPow2(Depth), "Depth must be a power of 2.");
            static constexpr int PosWidth = clog2(Depth);
            using frame_entry_t = frame_entry_t<PosWidth>;
            using position_t = ap_uint<PosWidth>;

            fsn_t lowestFSN = 0;
            fsn_t highestFSN = 0;
            frame_entry_t entries[Depth] = {};

            position_t positionOf(const fsn_t &fsn) {
                #pragma HLS inline
                return fsn & (Depth - 1);
            }

            /* Return the lookup entry for the given FSN. If the FSN is too old, this might point to a new
            entry (due to the nature of the ring). */
            frame_entry_t getEntry(const fsn_t &fsn) {
                #pragma HLS inline
                return entries[positionOf(fsn)];
            }

            void dropUntil(const fsn_t &fsn) {
                #pragma HLS inline
                if (!helpers::serialBefore(highestFSN, fsn)) {
                    lowestFSN = fsn;
                }
            }

            void insert(const fsn_t &fsn, const frame_entry_t &entry) {
                #pragma HLS inline
                // No check here, since this is in sync with the ring buffer of the sender.
                // If the sender buffer is full, we dont get any new entries either, so
                // we can implicitly avoid a check here.
                entries[positionOf(fsn)] = entry;
                highestFSN++;
            }

            /* Stream based interface. */
            void run(hls::stream<frame_lookup_table_request_t<PosWidth>> &in, hls::stream<frame_entry_t> &out) {
                #pragma HLS pipeline II=1
                #pragma HLS array_partition variable=entries complete
                frame_lookup_table_request_t<PosWidth> request;
                if (in.read_nb(request)) {
                    if (request.type == request_type::READ) {
                        out.write(getEntry(request.fsn));
                    } else if (request.type == request_type::DROP) {
                        dropUntil(request.fsn);
                    } else if (request.type == request_type::INSERT) {
                        insert(request.fsn, request.entry);
                    }
                }
            }

        };
    }
}

#endif  // LSP_SENDER_FRAME_LOOKUP_TABLE_HPP
