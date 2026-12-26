#include <cstdlib>
#include <limits>
#include <memory>
#include <libdeflate.h>

namespace {

unsigned char* compressPng(unsigned char* input, int length, int* written, int) {
    using Compressor = std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)>;
    thread_local Compressor compressor(libdeflate_alloc_compressor(1), libdeflate_free_compressor);
    if (!compressor) { return nullptr; }
    const auto size = static_cast<size_t>(length);
    const auto capacity = libdeflate_zlib_compress_bound(compressor.get(), size);
    auto* output = static_cast<unsigned char*>(std::malloc(capacity));
    if (!output) { return nullptr; }
    const auto result = libdeflate_zlib_compress(compressor.get(), input, size, output, capacity);
    if (result == 0 || result > static_cast<size_t>(std::numeric_limits<int>::max())) {
        std::free(output);
        return nullptr;
    }
    *written = static_cast<int>(result);
    return output;
}

} // namespace

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBIW_ZLIB_COMPRESS compressPng
#define STBIW_CRC32(bytes, length) libdeflate_crc32(0, bytes, static_cast<size_t>(length))
#define STBI_NO_STDIO
#include <stb_image.h>
#include <stb_image_write.h>

#define TINYEXR_IMPLEMENTATION
#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#include <tinyexr.h>
