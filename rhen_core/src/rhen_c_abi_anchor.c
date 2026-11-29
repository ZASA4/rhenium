#include "rhen/rhen_c_api.h"

uint32_t rhen_abi_version_code(void) {
    return (RHEN_VERSION_MAJOR * 10000U) + (RHEN_VERSION_MINOR * 100U) + RHEN_VERSION_PATCH;
}

const char* rhen_abi_identity_banner(void) {
    return RHEN_IDENTITY_STRING;
}
