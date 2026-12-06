#include "bayer1x.hpp"
#include "edge.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
#ifdef BAYER1X_WITH_NEF
    const char *help =
        "Usage: bayer-z8-direct [--nef] [--scale 1x|1.5x|2x] [-j 1..64] -o out.tif first.NEF [next.NEF ...]\n"
        "Fuse same-exposure Nikon HE/HE* NEFs or uncompressed Bayer DNGs at 1x, 1.5x, or 2x. First frame is the anchor.\n"
        "Output: uint16 camera-linear RGB TIFF on the anchor ActiveArea in sensor storage order.\n"
        "Default: --scale 1x, 1 CPU thread. Diagnostics (stage times, donor weights, RSS) on stderr in JSONL.\n";
#else
    const char *help =
        "Usage: bayer1x [--scale 1x|1.5x|2x] [-j 1..64] -o out.tif anchor.dng [frame1.dng ...]\n"
        "Fuse same-exposure uncompressed Bayer DNGs at 1x, 1.5x, or 2x. First frame is the anchor.\n"
        "Output: uint16 camera-linear RGB TIFF on the anchor ActiveArea in sensor storage order.\n"
        "Default: --scale 1x, 1 CPU thread. Diagnostics (stage times, donor weights, RSS) on stderr in JSONL.\n";
#endif
    std::vector<std::string> paths;
    std::string dst;
    bayer1x::Options opts;
    try {
        bool positional = false;
        for (int i = 1; i < argc; i++) {
            const std::string s = argv[i];
            if (!positional && (s == "--help" || s == "-h")) { fputs(help, stdout); return 0; }
#ifdef BAYER1X_WITH_NEF
            if (!positional && s == "--nef") { opts.force_nef = true; continue; }
#endif
            if (!positional && s == "--") { positional = true; continue; }
            if (!positional && s == "-o") {
                edge::require(dst.empty() && i + 1 < argc, "-o needs one output");
                dst = argv[++i];
                continue;
            }
            if (!positional && s == "--scale") {
                edge::require(i + 1 < argc, "--scale needs 1x, 1.5x, or 2x");
                const std::string v = argv[++i];
                if (v == "1x" || v == "1" || v == "1.0" || v == "1.0x") opts.scale = bayer1x::Scale::X1;
                else if (v == "1.5x" || v == "1.5") opts.scale = bayer1x::Scale::X1_5;
                else if (v == "2x" || v == "2" || v == "2.0" || v == "2.0x") opts.scale = bayer1x::Scale::X2;
                else edge::require(false, "--scale must be 1x, 1.5x, or 2x");
                continue;
            }
            if (!positional && (s == "-j" || s == "--threads")) {
                edge::require(i + 1 < argc, "-j needs 1..64");
                const std::string v = argv[++i];
                edge::require(!v.empty() && v.size() <= 2 &&
                                  std::all_of(v.begin(), v.end(), [](unsigned char c) { return c >= '0' && c <= '9'; }),
                              "-j needs 1..64");
                opts.threads = std::stoi(v);
                edge::require(opts.threads >= 1 && opts.threads <= 64, "-j needs 1..64");
                continue;
            }
            edge::require(positional || s.empty() || s.front() != '-', "unknown option: " + s);
            paths.emplace_back(argv[i]);
        }
        if (dst.empty() || paths.empty()) { fputs(help, stderr); return 2; }
        bayer1x::fuse_burst(dst, paths, opts);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bayer1x: %s\n", e.what());
        return 1;
    }
}
