#include "rhen_verifier.hpp"

#include <iostream>

#ifndef RHEN_VERIFY_TCB_LOC
#define RHEN_VERIFY_TCB_LOC 0
#endif

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: rhen-verify <artifact.rhen-proof>\n";
        return 1;
    }
    const auto rep = rhen::verify::verify_proof_file(argv[1]);
    std::cout << rep.to_json(RHEN_VERIFY_TCB_LOC);
    if (!rep.parse_ok) return 1;
    if (!rep.cryptographic_integrity_valid) return 2;
    if (!rep.mathematical_correctness_valid) return 3;
    return 0;
}
