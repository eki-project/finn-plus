#ifndef LSP_SENDER_RX_HPP
#define LSP_SENDER_RX_HPP

#include <hls_stream.h>
#include <hls_task.h>
#include "common.hpp"
#include "constants.hpp"
#include "helpers.hpp"
#include "utils.hpp"

namespace lsp {
    namespace sender {
        using namespace utils;
        using namespace messages;
        using credit_t = ap_uint<constants::CREDIT_LIMIT_WIDTH>;

        enum class parse_state : unsigned char {
            INITIAL_BEAT,
            BEAT
        };

        /* Parsing Stage 1: Read the header of the beat. */
        struct decoded_beat_t {
            // False in calls without a new beat. The later stages then send nothing
            bool valid = false;
            header_t header;
            bool isHeader = false;
            ap_uint<constants::BEAT_WIDTH> data;
            bool last = false;

            /** Decode `beat` if `valid`. Without a new beat, `header` keeps `previousHeader`, because
            the next beat of the frame still needs it. */
            template<ethertype_or_tag Tag>
            static decoded_beat_t decode(const beat_t &beat, bool valid, bool isHeader, const header_t &previousHeader) {
                decoded_beat_t decoded;
                static constexpr int HeaderOffset = getOffsetFromEthertype(Tag);
                if (valid && isHeader) {
                    decoded.header = header_t::unpack(beat.data >> HeaderOffset);
                } else {
                    decoded.header = previousHeader;
                }
                decoded.valid = valid;
                decoded.isHeader = valid && isHeader;
                decoded.data = beat.data;
                decoded.last = beat.last;
                return decoded;
            }
        };

        /* Parsing Stage 2: Parse every chunk as a credit update. */
        struct credit_chunked_beat_t {
            bool valid = false;
            header_t header;
            bool isHeader = false;
            ap_uint<constants::BEAT_WIDTH> data;
            bool last = false;
            credit_record_t records[constants::CHUNKS_PER_BEAT];
            // Only set for the chunks of a valid CREDIT_ACK beat between the headers and the end of
            // the entries (payloadChunks), so the zero padding is not parsed as a record
            bool validCreditRecord[constants::CHUNKS_PER_BEAT] = {};

            using chunk_count_t = ap_uint<constants::PAYLOADCHUNKS_WIDTH>;

            /** Split `beat` into credit records. `chunksLeft` is the caller's register of the frame's
            entry chunks behind the current beat. */
            template<ethertype_or_tag Tag>
            static credit_chunked_beat_t decode(const decoded_beat_t &beat, chunk_count_t &chunksLeft) {
                credit_chunked_beat_t decoded;
                decoded.valid = beat.valid;
                decoded.header = beat.header;
                decoded.isHeader = beat.isHeader;
                decoded.data = beat.data;
                decoded.last = beat.last;
                const bool isCreditBeat = beat.valid && beat.header.frameType == constants::FRAME_CREDIT_ACK;
                static constexpr int ChunkAfterHeader = (getOffsetFromEthertype(Tag) / constants::CHUNK_SIZE_BITS) + 1;
                // Entry chunks in the header beat behind the headers
                static constexpr int EntriesInHeaderBeat = constants::CHUNKS_PER_BEAT - ChunkAfterHeader;
                const chunk_count_t payloadChunks = beat.header.payloadChunks;
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    decoded.records[i] = credit_record_t::unpack(beat.data.range((i + 1) * constants::CHUNK_SIZE_BITS - 1, i * constants::CHUNK_SIZE_BITS));
                    // Each compare is against a constant, so no adder sits in front of it
                    const bool isEntry = beat.isHeader
                        ? (i >= ChunkAfterHeader && payloadChunks > i - ChunkAfterHeader)
                        : chunksLeft > i;
                    decoded.validCreditRecord[i] = isCreditBeat && isEntry;
                }

                // Count down only on real beats. Saturate at 0, so beats behind the entries stay invalid
                if (beat.valid) {
                    if (beat.isHeader) {
                        chunksLeft = payloadChunks > EntriesInHeaderBeat ? chunk_count_t(payloadChunks - EntriesInHeaderBeat) : chunk_count_t(0);
                    } else {
                        chunksLeft = chunksLeft > constants::CHUNKS_PER_BEAT ? chunk_count_t(chunksLeft - constants::CHUNKS_PER_BEAT) : chunk_count_t(0);
                    }
                }
                return decoded;
            }
        };

        /* Parse Stage 3: Send credit updates. Since we only update a stream once per beat, there is no double write on one FIFO. */
        template<ethertype_or_tag Tag, size_t Streams>
        void sendCreditUpdates(const credit_chunked_beat_t &chunked, hls::stream<credit_t> newCreditLimit[Streams]) {
            #pragma HLS inline
            for (int s = 0; s < Streams; s++) {
                bool found = false;
                credit_t limit = 0;
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    if (chunked.validCreditRecord[i] && chunked.records[i].stream == s) {
                        limit = chunked.records[i].limit;
                        found = true;
                    }
                }
                if (found) {
                    newCreditLimit[s].write(limit);
                }
            }
        }

        /* Check the header and send ACK / NACK updates to the frame buffer. */
        inline void sendControlUpdate(const decoded_beat_t &beat, hls::stream<ctrl_message_t> &ctrlOut) {
            #pragma HLS inline
            if (beat.valid && beat.isHeader) {
                if (beat.header.frameType == constants::FRAME_CREDIT_ACK) {
                    ctrlOut.write(ctrl_message_t{beat.header.frameSequenceNumber, message_type::ACK});
                } else if (beat.header.frameType == constants::FRAME_NACK) {
                    ctrlOut.write(ctrl_message_t{beat.header.frameSequenceNumber, message_type::NACK});
                }
            }
        }

        /* Parse a new beat every cycle, send out credit messages and control updates. The stages run
        in reverse order, so each stage works on the result of the previous call. Connection only
        gives every connection its own static state. newCreditLimit is an array parameter, not an
        array reference: the C simulation model of hls::task passes a stream array as a pointer. */
        template<int Connection, ethertype_or_tag Tag, size_t Streams>
        void parseBeat(
            hls::stream<beat_t> &fromCMAC,
            hls::stream<credit_t> newCreditLimit[Streams],
            hls::stream<ctrl_message_t> &ctrlOut
        ) {
            #pragma HLS pipeline II=1
            static parse_state state = parse_state::INITIAL_BEAT;
            static decoded_beat_t decoded;
            static credit_chunked_beat_t chunked;
            static credit_chunked_beat_t::chunk_count_t chunksLeft = 0;

            // Send ACK/NACK to the frame buffer
            sendControlUpdate(decoded, ctrlOut);

            // Send new credit updates to all streams
            sendCreditUpdates<Tag, Streams>(chunked, newCreditLimit);

            // Parse every chunk in parallel as a credit record
            chunked = credit_chunked_beat_t::decode<Tag>(decoded, chunksLeft);

            // Read and decode the newest beat. Without a beat, decoded is invalid and keeps the header.
            // The fcsGate sets user on every beat of a frame with a bad FCS, so the whole frame is
            // dropped from its first beat on
            beat_t beat;
            const bool beatRead = fromCMAC.read_nb(beat);
            const bool goodBeat = beatRead && !beat.user;
            decoded = decoded_beat_t::decode<Tag>(beat, goodBeat, state == parse_state::INITIAL_BEAT, decoded.header);

            // The next beat starts a frame if this one ended it
            if (beatRead) {
                state = beat.last ? parse_state::INITIAL_BEAT : parse_state::BEAT;
            }
        }
    }
}

#endif
