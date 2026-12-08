#ifndef LSP_SENDER_UTILS_HPP
#define LSP_SENDER_UTILS_HPP

#include "constants.hpp"

namespace lsp {
    namespace sender {
        using fsn_t = ap_uint<constants::FSN_WIDTH>;
        using beat_count_t = ap_uint<clog2(constants::MAX_BEATS_PER_FRAME + 1)>;

        enum class message_type : unsigned char {
            ACK,
            NACK
        };

        struct ctrl_message_t {
            fsn_t fsn;
            message_type type;
        };
    }
}

#endif
