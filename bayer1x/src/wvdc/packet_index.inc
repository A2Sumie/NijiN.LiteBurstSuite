    size_t pos = hdr.first_slh_off;
    for (int s = 0; s < geom.n_slices; ++s) {
        if (pos + 6u > len ||
            rd_be16(data + pos) != 0xFF20u ||
            rd_be16(data + pos + 2) != 4u ||
            rd_be16(data + pos + 4) != static_cast<uint16_t>(s)) [[unlikely]] {
            err = "Malformed or truncated SLH slice header";
            throw std::runtime_error(err);
        }
        pos += 6u;
        const int p0 = s * geom.precs_per_slice;
        const int p1 = std::min(geom.n_prec, p0 + geom.precs_per_slice);
        for (int p = p0; p < p1; ++p) {
            if (pos + 12u > len) [[unlikely]] {
                err = "Truncated precinct header";
                throw std::runtime_error(err);
            }
            const size_t body_len = rd_be24(data + pos);
            const size_t total = 12u + body_len;
            if (body_len == 0 || pos + total > len) [[unlikely]] {
                err = "Truncated precinct body";
                throw std::runtime_error(err);
            }
            prec_spans[static_cast<size_t>(p)] = PrecinctSpan{pos, total};
            pos += total;
        }
    }
    if (pos + 2u > len || rd_be16(data + pos) != 0xFF11u) [[unlikely]] {
        err = "Missing TicoRAW EOC marker (0xFF11)";
        throw std::runtime_error(err);
    }

