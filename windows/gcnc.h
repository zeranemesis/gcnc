#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Cross-platform C ABI for GCNC (Windows, Linux, macOS, Android, iOS).
   - Paths passed to *_open / *_game_* / *_verify are NUL-terminated UTF-8.
   - gcnc_open_utf16 accepts a NUL-terminated UTF-16 path (native on Windows).
   - gcnc_open_fd duplicates a POSIX/Android file descriptor without taking ownership.
   - Zero-based game index. A null handle or negative return indicates an error;
     call gcnc_last_error() on the same thread for the diagnostic message.
   - Serialize calls per handle. Do not edit the archive while open.
   - The caller owns all destination buffers. */

const char *gcnc_version(void);
int32_t gcnc_last_error(char *dst, uint32_t cap);

void *gcnc_open(const char *path, uint32_t game_id);
void *gcnc_open_with_cache(const char *path, uint32_t game_id, uint32_t cache_bytes);
void *gcnc_open_utf16(const uint16_t *wpath, uint32_t game_id);
void *gcnc_open_fd(int32_t fd, uint32_t game_id);

uint64_t gcnc_size(const void *handle);
int64_t gcnc_read(void *handle, uint64_t offset, uint8_t *dst, uint32_t len);
void gcnc_close(void *handle);

int32_t gcnc_game_count(const char *path);
int32_t gcnc_game_name(const char *path, uint32_t game_id, char *dst, uint32_t cap);
int32_t gcnc_verify(const char *path, const char *expected_sha256);

#ifdef __cplusplus
}
#endif
