#ifndef LSP_SENDER_FRAME_CLOSER_HPP
#define LSP_SENDER_FRAME_CLOSER_HPP


#include <ap_int.h>
#include <hls_stream.h>
#include "common.hpp"
#include "constants.hpp"
#include "planner.hpp"

using namespace lsp::sender;

namespace lsp {
    namespace sender {
        struct assembled_beat_t {
            ap_uint<constants::BEAT_WIDTH> data;
            bool isHead;
        };

        /* Given an incoming stream of planned beats, hold back the header beat until the number of payload chunks is known,
        then modify the header accordingly and send it.
        In:     A0, A1, A2,   B0, B1, B2   (A0 and B0 have empty payloadChunks in LSP header).
        Out:    A1, A2, A0,   B1, B2, B0   (A0 and B0 have filled payloadChunks values).
        */
        template<utils::ethertype_or_tag Tag>
        struct frame_closer_t {
            static constexpr int HeaderOffset = utils::getOffsetFromEthertype(Tag);
            ap_uint<constants::BEAT_WIDTH> header;
            bool headerPending = false;

            void run(hls::stream<planned_beat_t> &in, hls::stream<assembled_beat_t> &out) {
                #pragma HLS pipeline II=1
                planned_beat_t item;
                const bool hasItem = in.read_nb(item);

                // If we need to send the header we use the gap created by the last beat:
                // When a beat closes a frame, the next beat contains the next header and needs to
                // be held back, so we can use gap to send the previous header.
                if (headerPending) {
                    out.write(assembled_beat_t{header, true});
                    headerPending = false;
                } else if (hasItem && item.hasData && !item.isHeader) {
                    out.write(assembled_beat_t{item.data, false});
                }

                // Either read a new header or reuse the old one
                ap_uint<constants::BEAT_WIDTH> beat0 = (hasItem && item.isHeader) ? item.data : header;
                if (hasItem && item.closesFrame) {
                    messages::header_t msg = messages::header_t::unpack(
                        beat0.range(
                            HeaderOffset + messages::header_t::WIDTH - 1,
                            HeaderOffset
                        )
                    );
                    // Copy the payloadChunks value transmitted in the frame-closing beat into the first beat
                    // and repack it
                    msg.payloadChunks = item.payloadChunks;
                    beat0.range(
                        HeaderOffset + messages::header_t::WIDTH - 1,
                        HeaderOffset
                    ) = msg.pack();
                    headerPending = true;
                }
                header = beat0;
            }
        };

        /* hls::task needs a free function. Every connection gets its own instantiation through Connection,
        and with it its own frame closer. */
        template<int Connection, utils::ethertype_or_tag Tag>
        void frameCloser(hls::stream<planned_beat_t> &in, hls::stream<assembled_beat_t> &out) {
            #pragma HLS pipeline II=1
            static frame_closer_t<Tag> closer;
            closer.run(in, out);
        }
    }
}


#endif
