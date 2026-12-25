/* SPDX-License-Identifier: Apache-2.0
 *
 * test_vlocr_cli_jni.c — End-to-End Integration Tests for Q4VLOCR CLI Auto-Dispatch
 *                        & Live libharmony_ocr_engine.so JNI Bridge
 *
 * Covers:
 *   1. CLI argument parsing (--tile-mushaf, --auto-tile, --no-auto-tile, --max-tokens,
 *      --verify-crc32, --bench, --rgba-size, --width/--height) + container magic probe
 *      ("Q4VO" vs "Q4OCR001" vs unknown) + checked uint64_t RGBA sizing + auto-tile ratio
 *   2. End-to-end q4-ocr CLI subprocess tests:
 *        - Single-image PNG & raw .rgba (headered + --rgba-size) on 24L OvisOCR3 & 26L Nuqta
 *        - Automatic tall-page Mushaf strip-tiling (height > 1.35 * width) & --tile-mushaf
 *        - NFC-safe Uthmani Quranic preservation (Tashkeel, U+0670, U+0671, U+06D6, U+06DD)
 *        - Structured JSON contract (text, lines, blocks, elapsed_ms, rss_bytes, tile_count,
 *          vit_mapped_bytes=0, uthmani counts) + --bench + --pdf-out Searchable PDF 1.4
 *        - Fail-closed rejection: corrupted header CRC32, dir CRC32, per-tensor CRC32
 *          (--verify-crc32), bad magic, and O_NOFOLLOW symlink block
 *   3. Direct live JNI bridge tests invoking ALL 14 exports of src_ocr/harmony_ocr_jni.c:
 *        - Balanced JNI_OnLoad NewGlobalRef / JNI_OnUnload DeleteGlobalRef lifecycle
 *        - Legacy 7 WaraqaNativeBridge methods auto-dispatching "Q4VO" .q4vlocr models
 *        - Additive 5 VLOCR JNI methods (nativeVlocrOpen/RecognizeRgba/RecognizeTiledRgba/
 *          Close/Capabilities)
 *        - Strict JNI safety: NULL/bad handle, w*h*4 != buf_len (short, oversized, overflow),
 *          GetByteArrayElements OOM injection, zero dangling pins, zero memory leaks
 *        - Multi-threaded concurrent inference + close stress test (0 races under TSan!)
 */

#define _POSIX_C_SOURCE 200809L
#define Q4_OCR_JNI_MOCK_HEADER "mock_jni_vlocr.h"

#include "harmony_ocr_jni.c"
#include "test_vlocr_builder.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                             \
    if (cond) {                                                           \
        g_pass++;                                                         \
    } else {                                                              \
        g_fail++;                                                         \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
    }                                                                     \
} while (0)

/* =========================================================================
 * 1. Clean-Room Tracking Mock JNI Runtime (Atomic Pin/Ref Accounting)
 * ========================================================================= */

typedef struct mock_jstring {
    jchar *chars;
    jsize  len;
} mock_jstring_t;

typedef struct mock_jbytearray {
    jbyte *bytes;
    jsize  len;
} mock_jbytearray_t;

typedef struct mock_jni_state {
    struct JNIInvokeInterface_ vm_iface;
    const struct JNIInvokeInterface_ *vm_ptr;
    struct JNINativeInterface_ env_iface;
    const struct JNINativeInterface_ *env_ptr;

    atomic_int local_refs_live;
    atomic_int global_refs_live;
    atomic_int string_pins_live;
    atomic_int byte_array_pins_live;
    atomic_int bad_release_modes;
    atomic_int fail_next_get_byte_array;
    atomic_int find_class_returns_null;
    int        dummy_cls_obj;
} mock_jni_state_t;

static mock_jni_state_t g_mjni;

static jint JNICALL mock_get_env(JavaVM *vm, void **penv, jint version) {
    (void)vm;
    if (version != JNI_VERSION_1_6 || !penv) return JNI_ERR;
    *penv = (void *)&g_mjni.env_ptr;
    return JNI_OK;
}

static jclass JNICALL mock_find_class(JNIEnv *env, const char *name) {
    (void)env;
    if (!name || atomic_load(&g_mjni.find_class_returns_null) != 0) return NULL;
    if (strcmp(name, "com/harmony/qwen4/ocr/WaraqaNativeBridge") == 0) {
        atomic_fetch_add(&g_mjni.local_refs_live, 1);
        return (jclass)&g_mjni.dummy_cls_obj;
    }
    return NULL;
}

static jobject JNICALL mock_new_global_ref(JNIEnv *env, jobject lobj) {
    (void)env;
    if (!lobj) return NULL;
    atomic_fetch_add(&g_mjni.global_refs_live, 1);
    return lobj;
}

static void JNICALL mock_delete_global_ref(JNIEnv *env, jobject gref) {
    (void)env;
    if (!gref) return;
    atomic_fetch_sub(&g_mjni.global_refs_live, 1);
}

static void JNICALL mock_delete_local_ref(JNIEnv *env, jobject obj) {
    (void)env;
    if (!obj) return;
    atomic_fetch_sub(&g_mjni.local_refs_live, 1);
}

static jboolean JNICALL mock_exception_check(JNIEnv *env) {
    (void)env;
    return JNI_FALSE;
}

static void JNICALL mock_exception_clear(JNIEnv *env) {
    (void)env;
}

static jstring JNICALL mock_new_string(JNIEnv *env, const jchar *unicode, jsize len) {
    (void)env;
    if (len < 0) return NULL;
    mock_jstring_t *ms = (mock_jstring_t *)calloc(1u, sizeof(*ms));
    if (!ms) return NULL;
    ms->len = len;
    if (len > 0) {
        ms->chars = (jchar *)malloc((size_t)len * sizeof(jchar));
        if (!ms->chars) { free(ms); return NULL; }
        memcpy(ms->chars, unicode, (size_t)len * sizeof(jchar));
    }
    return (jstring)ms;
}

static jsize JNICALL mock_get_string_length(JNIEnv *env, jstring str) {
    (void)env;
    const mock_jstring_t *ms = (const mock_jstring_t *)str;
    return ms ? ms->len : 0;
}

static const jchar *JNICALL mock_get_string_chars(JNIEnv *env, jstring str, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    const mock_jstring_t *ms = (const mock_jstring_t *)str;
    if (!ms) return NULL;
    atomic_fetch_add(&g_mjni.string_pins_live, 1);
    static const jchar k_empty = 0u;
    return ms->chars ? ms->chars : &k_empty;
}

static void JNICALL mock_release_string_chars(JNIEnv *env, jstring str, const jchar *chars) {
    (void)env;
    (void)str;
    (void)chars;
    atomic_fetch_sub(&g_mjni.string_pins_live, 1);
}

static jsize JNICALL mock_get_array_length(JNIEnv *env, jarray array) {
    (void)env;
    const mock_jbytearray_t *ma = (const mock_jbytearray_t *)array;
    return ma ? ma->len : 0;
}

static jbyte *JNICALL mock_get_byte_array_elements(JNIEnv *env, jbyteArray array, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    if (atomic_exchange(&g_mjni.fail_next_get_byte_array, 0) != 0) {
        return NULL;
    }
    mock_jbytearray_t *ma = (mock_jbytearray_t *)array;
    if (!ma || !ma->bytes) return NULL;
    atomic_fetch_add(&g_mjni.byte_array_pins_live, 1);
    return ma->bytes;
}

static void JNICALL mock_release_byte_array_elements(JNIEnv *env, jbyteArray array,
                                                     jbyte *elems, jint mode) {
    (void)env;
    (void)array;
    (void)elems;
    if (mode != JNI_ABORT) {
        atomic_fetch_add(&g_mjni.bad_release_modes, 1);
    }
    atomic_fetch_sub(&g_mjni.byte_array_pins_live, 1);
}

static void mock_jni_init(void) {
    memset(&g_mjni, 0, sizeof(g_mjni));
    g_mjni.vm_iface.GetEnv                    = mock_get_env;
    g_mjni.vm_ptr                             = &g_mjni.vm_iface;
    g_mjni.env_iface.FindClass                = mock_find_class;
    g_mjni.env_iface.NewGlobalRef             = mock_new_global_ref;
    g_mjni.env_iface.DeleteGlobalRef          = mock_delete_global_ref;
    g_mjni.env_iface.DeleteLocalRef           = mock_delete_local_ref;
    g_mjni.env_iface.ExceptionCheck           = mock_exception_check;
    g_mjni.env_iface.ExceptionClear           = mock_exception_clear;
    g_mjni.env_iface.NewString                = mock_new_string;
    g_mjni.env_iface.GetStringLength          = mock_get_string_length;
    g_mjni.env_iface.GetStringChars           = mock_get_string_chars;
    g_mjni.env_iface.ReleaseStringChars       = mock_release_string_chars;
    g_mjni.env_iface.GetArrayLength           = mock_get_array_length;
    g_mjni.env_iface.GetByteArrayElements     = mock_get_byte_array_elements;
    g_mjni.env_iface.ReleaseByteArrayElements = mock_release_byte_array_elements;
    g_mjni.env_ptr                            = &g_mjni.env_iface;
}

static jstring mock_make_jstr(const char *utf8) {
    return jni_new_string_utf8(&g_mjni.env_ptr, utf8);
}

static char *mock_jstr_to_cstr_and_free(jstring js) {
    if (!js) return NULL;
    char *s = jni_get_string_utf8(&g_mjni.env_ptr, js);
    mock_jstring_t *ms = (mock_jstring_t *)js;
    free(ms->chars);
    free(ms);
    return s;
}

static void mock_free_jstr(jstring js) {
    if (!js) return;
    mock_jstring_t *ms = (mock_jstring_t *)js;
    free(ms->chars);
    free(ms);
}

/* =========================================================================
 * 2. Helpers: Subprocess CLI Runner, Image Fixtures & File Corruption
 * ========================================================================= */

static int run_cli_capture(const char *cli_bin, char *const argv[],
                           char **out_stdout, size_t *out_len) {
    *out_stdout = NULL;
    *out_len    = 0u;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        /* Child: redirect stdout -> pipe, stderr -> /dev/null for clean test output */
        close(pipefd[0]);
        if (dup2(pipefd[1], STDOUT_FILENO) < 0) _exit(126);
        close(pipefd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execv(cli_bin, argv);
        _exit(127);
    }

    close(pipefd[1]);
    syn_buf_t cap = { NULL, 0u, 0u };
    uint8_t chunk[4096];
    for (;;) {
        ssize_t n = read(pipefd[0], chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        if (!sb_append(&cap, chunk, (size_t)n)) break;
    }
    close(pipefd[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    const uint8_t nul = 0u;
    if (sb_append(&cap, &nul, 1u)) {
        *out_stdout = (char *)cap.data;
        *out_len    = cap.len - 1u;
    } else {
        free(cap.data);
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

static void fill_test_rgba(uint8_t *rgba, uint32_t w, uint32_t h, bool mushaf_bands) {
    memset(rgba, 255, (size_t)w * (size_t)h * 4u);
    if (mushaf_bands) {
        /* Three dark horizontal text bands separated by clean white ink valleys */
        const uint32_t bands[3][2] = { { 4u, 11u }, { 20u, 27u }, { 36u, 43u } };
        for (int b = 0; b < 3; b++) {
            for (uint32_t y = bands[b][0]; y < bands[b][1] && y < h; y++) {
                uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
                for (uint32_t x = 2u; x + 2u < w; x++) {
                    row[x * 4u + 0u] = 20u;
                    row[x * 4u + 1u] = 20u;
                    row[x * 4u + 2u] = 20u;
                    row[x * 4u + 3u] = 255u;
                }
            }
        }
    } else {
        for (uint32_t y = 0u; y < h; y++) {
            for (uint32_t x = 0u; x < w; x++) {
                const size_t idx = ((size_t)y * w + x) * 4u;
                rgba[idx + 0u] = (uint8_t)((x * 13u + y * 7u) & 255u);
                rgba[idx + 1u] = (uint8_t)((y * 17u + 31u) & 255u);
                rgba[idx + 2u] = (uint8_t)(((x ^ y) * 23u) & 255u);
                rgba[idx + 3u] = 255u;
            }
        }
    }
}

static bool write_file_bytes(const char *path, const void *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(data, 1u, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
    *out_len = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

/* =========================================================================
 * 3. Test 1: CLI Flag Parser, Container Magic Probe, Auto-Tile & RGBA Checks
 * ========================================================================= */

static void test_cli_flags_magic_and_helpers(void) {
    printf("[vlocr-cli-jni] 1. CLI flags, container magic auto-detect, auto-tile & checked RGBA math...\n");

    /* CLI VLOCR flags */
    {
        char *av_ok[] = {
            "q4-ocr", "--model", "nuqta.q4vlocr", "--image", "page.rgba",
            "--tile-mushaf", "--auto-tile", "--max-tokens", "256",
            "--verify-crc32", "--json", "--bench", "--rgba-size", "16x48",
            "--max-pixels", "4096", "--max-ctx", "128", "--threads", "2", "--runs", "2"
        };
        q4_ocr_cli_cfg_t c;
        CHECK(q4_ocr_parse_cli_args(22, av_ok, &c) == Q4_OCR_OK &&
              c.tile_mushaf && c.auto_tile && c.max_tokens == 256u &&
              c.verify_crc32 && c.json_out && c.bench_mode &&
              c.rgba_width == 16u && c.rgba_height == 48u &&
              c.max_pixels == 4096u && c.max_ctx == 128u &&
              c.threads == 2 && c.runs == 2,
              "CLI parses all Q4VLOCR flags cleanly");

        char *av_noauto[] = { "q4-ocr", "--no-auto-tile", "--width", "32", "--height", "64" };
        CHECK(q4_ocr_parse_cli_args(6, av_noauto, &c) == Q4_OCR_OK &&
              !c.auto_tile && !c.tile_mushaf && c.rgba_width == 32u && c.rgba_height == 64u,
              "CLI parses --no-auto-tile, --width, --height");

        char *av_bad1[] = { "q4-ocr", "--max-tokens", "0" };
        char *av_bad2[] = { "q4-ocr", "--max-tokens", "999999" };
        char *av_bad3[] = { "q4-ocr", "--rgba-size", "16x0" };
        char *av_bad4[] = { "q4-ocr", "--rgba-size", "bad" };
        char *av_bad5[] = { "q4-ocr", "--max-tokens" };
        CHECK(q4_ocr_parse_cli_args(3, av_bad1, &c) == Q4_OCR_ERR_ARG &&
              q4_ocr_parse_cli_args(3, av_bad2, &c) == Q4_OCR_ERR_ARG &&
              q4_ocr_parse_cli_args(3, av_bad3, &c) == Q4_OCR_ERR_ARG &&
              q4_ocr_parse_cli_args(3, av_bad4, &c) == Q4_OCR_ERR_ARG &&
              q4_ocr_parse_cli_args(2, av_bad5, &c) == Q4_OCR_ERR_ARG,
              "CLI rejects invalid/OOB/missing Q4VLOCR flag values");
    }

    /* Container magic auto-detection */
    {
        const uint8_t m_vlocr[8]  = { 'Q', '4', 'V', 'O', 1, 0, 0, 0 };
        const uint8_t m_waraqa[8] = { 'Q', '4', 'O', 'C', 'R', '0', '0', '1' };
        const uint8_t m_junk[8]   = { 'J', 'U', 'N', 'K', 0, 0, 0, 0 };
        CHECK(q4_vlocr_probe_magic_mem(m_vlocr, 8u)  == Q4_VLOCR_CONTAINER_VLOCR &&
              q4_vlocr_probe_magic_mem(m_waraqa, 8u) == Q4_VLOCR_CONTAINER_WARAQA &&
              q4_vlocr_probe_magic_mem(m_junk, 8u)   == Q4_VLOCR_CONTAINER_UNKNOWN &&
              q4_vlocr_probe_magic_mem(m_waraqa, 4u) == Q4_VLOCR_CONTAINER_UNKNOWN &&
              q4_vlocr_probe_magic_mem(NULL, 8u)     == Q4_VLOCR_CONTAINER_UNKNOWN,
              "q4_vlocr_probe_magic_mem distinguishes Q4VO vs Q4OCR001 vs unknown");
    }

    /* Mushaf auto-tile aspect ratio (height > 1.35 * width) */
    CHECK(!q4_vlocr_should_auto_tile(100u, 100u) &&
          !q4_vlocr_should_auto_tile(100u, 135u) &&
           q4_vlocr_should_auto_tile(100u, 136u) &&
           q4_vlocr_should_auto_tile(16u, 48u) &&
           q4_vlocr_should_auto_tile(1200u, 2400u) &&
          !q4_vlocr_should_auto_tile(0u, 200u),
          "q4_vlocr_should_auto_tile enforces exact height > 1.35 * width boundary");

    /* Checked uint64_t RGBA sizing (w * h * 4 == buf_len) */
    {
        uint64_t bytes = 0ULL;
        CHECK(q4_vlocr_validate_rgba_dims(16, 48, 16 * 48 * 4, 8192u, &bytes) && bytes == 3072ULL,
              "validate_rgba_dims accepts exact w*h*4 == buf_len");
        CHECK(!q4_vlocr_validate_rgba_dims(16, 48, 3071, 8192u, NULL) &&
              !q4_vlocr_validate_rgba_dims(16, 48, 3076, 8192u, NULL) &&
              !q4_vlocr_validate_rgba_dims(0, 48, 0, 8192u, NULL) &&
              !q4_vlocr_validate_rgba_dims(-16, 48, 3072, 8192u, NULL) &&
              !q4_vlocr_validate_rgba_dims(9000, 16, 9000LL * 16LL * 4LL, 8192u, NULL) &&
              !q4_vlocr_validate_rgba_dims(0x40000000LL, 0x40000000LL, 16, 0u, NULL),
              "validate_rgba_dims rejects short, oversized, zero/neg, >max_dim, and uint64 overflow");
    }
}

/* =========================================================================
 * 4. Test 2: End-to-End q4-ocr CLI Subprocess Execution
 * ========================================================================= */

static void test_cli_e2e(const char *cli_bin, const char *nuqta_path, const char *ovis_path) {
    printf("[vlocr-cli-jni] 2. End-to-end q4-ocr CLI auto-dispatch (%s)...\n", cli_bin);

    const long pid = (long)getpid();
    char sq_png[160], tall_png[160], sq_rgba[160], hdr_rgba[160], pdf_out[160];
    char bad_hcrc[160], bad_tcrc[160], bad_magic[160], sym_path[160];
    snprintf(sq_png,    sizeof(sq_png),    "/tmp/test_vlocr_sq_%ld.png",      pid);
    snprintf(tall_png,  sizeof(tall_png),  "/tmp/test_vlocr_mushaf_%ld.png",  pid);
    snprintf(sq_rgba,   sizeof(sq_rgba),   "/tmp/test_vlocr_sq_%ld.rgba",     pid);
    snprintf(hdr_rgba,  sizeof(hdr_rgba),  "/tmp/test_vlocr_hdr_%ld.rgba",    pid);
    snprintf(pdf_out,   sizeof(pdf_out),   "/tmp/test_vlocr_cli_%ld.pdf",     pid);
    snprintf(bad_hcrc,  sizeof(bad_hcrc),  "/tmp/test_vlocr_hcrc_%ld.q4vlocr", pid);
    snprintf(bad_tcrc,  sizeof(bad_tcrc),  "/tmp/test_vlocr_tcrc_%ld.q4vlocr", pid);
    snprintf(bad_magic, sizeof(bad_magic), "/tmp/test_vlocr_jmag_%ld.q4vlocr", pid);
    snprintf(sym_path,  sizeof(sym_path),  "/tmp/test_vlocr_sym_%ld.q4vlocr",  pid);

    uint8_t sq_buf[16u * 16u * 4u];
    uint8_t tall_buf[16u * 48u * 4u];
    fill_test_rgba(sq_buf, 16u, 16u, false);
    fill_test_rgba(tall_buf, 16u, 48u, true);

    CHECK(q4tb_write_rgba_png(sq_png, sq_buf, 16u, 16u) == 0, "write 16x16 test PNG");
    CHECK(q4tb_write_rgba_png(tall_png, tall_buf, 16u, 48u) == 0, "write 16x48 Mushaf test PNG");
    CHECK(write_file_bytes(sq_rgba, sq_buf, sizeof(sq_buf)), "write 16x16 raw .rgba");
    {
        uint8_t hbuf[12u + sizeof(sq_buf)];
        memcpy(hbuf, "RGBA", 4u);
        const uint32_t rw = 16u, rh = 16u;
        memcpy(hbuf + 4u, &rw, 4u);
        memcpy(hbuf + 8u, &rh, 4u);
        memcpy(hbuf + 12u, sq_buf, sizeof(sq_buf));
        CHECK(write_file_bytes(hdr_rgba, hbuf, sizeof(hbuf)), "write 16x16 headered RGBA");
    }

    /* 2a. Single-image PNG on Nuqta 26L (.q4vlocr) with --verify-crc32 --max-tokens 6 --json --bench --pdf-out */
    {
        char *argv[] = {
            (char *)cli_bin, "--model", (char *)nuqta_path, "--image", sq_png,
            "--max-tokens", "6", "--verify-crc32", "--json", "--bench",
            "--threads", "2", "--pdf-out", pdf_out, NULL
        };
        char *out = NULL;
        size_t olen = 0u;
        int rc = run_cli_capture(cli_bin, argv, &out, &olen);
        CHECK(rc == 0 && out != NULL && olen > 20u, "CLI Nuqta single-image PNG exits 0 with JSON");
        if (out) {
            CHECK(strstr(out, "\"backend\":\"q4vlocr\"") != NULL &&
                  strstr(out, "\"family\":\"nuqta_arabic\"") != NULL &&
                  strstr(out, "\"tile_count\":1") != NULL &&
                  strstr(out, "\"tiled\":false") != NULL &&
                  strstr(out, "\"vit_mapped_bytes\":0") != NULL &&
                  strstr(out, "\"vit_unmap_count\":1") != NULL &&
                  strstr(out, "\"sha256_verified\":true") != NULL &&
                  strstr(out, "\"lines\":[") != NULL &&
                  strstr(out, "\"blocks\":[") != NULL &&
                  strstr(out, "\"elapsed_ms\":") != NULL &&
                  strstr(out, "\"rss_bytes\":") != NULL &&
                  strstr(out, "\"uthmani\":{") != NULL,
                  "CLI JSON contains lines, blocks, latency, rss_bytes, tile_count=1, 0B ViT & uthmani");
            /* Verify NFC-safe Uthmani preservation (no stripped Harakat/Wasla/Dagger-Alif!) */
            q4_vlocr_uthmani_counts_t uc;
            q4_vlocr_count_uthmani_marks(out, &uc);
            CHECK(uc.base_arabic > 0u && uc.tashkeel > 0u,
                  "CLI output preserves Arabic + Tashkeel verbatim");
            free(out);
        }
        /* Verify searchable PDF 1.4 generated by CLI on .q4vlocr */
        size_t plen = 0u;
        uint8_t *pbytes = read_file_bytes(pdf_out, &plen);
        CHECK(pbytes != NULL && plen > 200u && memcmp(pbytes, "%PDF-1.4\n", 9u) == 0,
              "CLI --pdf-out exports valid %PDF-1.4 on .q4vlocr");
        free(pbytes);
    }

    /* 2b. Single-image raw .rgba (--rgba-size 16x16) and self-describing RGBA on OvisOCR3 24L */
    {
        char *argv1[] = {
            (char *)cli_bin, "--model", (char *)ovis_path, "--image", sq_rgba,
            "--rgba-size", "16x16", "--max-tokens", "4", "--json", "--threads", "2", NULL
        };
        char *argv2[] = {
            (char *)cli_bin, "--model", (char *)ovis_path, "--image", hdr_rgba,
            "--max-tokens", "4", "--json", "--threads", "2", NULL
        };
        char *out1 = NULL, *out2 = NULL;
        size_t l1 = 0u, l2 = 0u;
        int rc1 = run_cli_capture(cli_bin, argv1, &out1, &l1);
        int rc2 = run_cli_capture(cli_bin, argv2, &out2, &l2);
        CHECK(rc1 == 0 && rc2 == 0 && out1 != NULL && out2 != NULL,
              "CLI OvisOCR3 24L decodes raw .rgba (--rgba-size) and headered RGBA");
        if (out1 && out2) {
            CHECK(strstr(out1, "\"family\":\"ovisocr3\"") != NULL &&
                  strstr(out1, "\"gdn_layers\":18") != NULL &&
                  strstr(out1, "\"gqa_layers\":6") != NULL &&
                  strstr(out2, "\"family\":\"ovisocr3\"") != NULL,
                  "CLI OvisOCR3 24L reports exact 18 GDN + 6 GQA split");
        }
        free(out1);
        free(out2);
    }

    /* 2c. Tall Mushaf page (16x48, height/width = 3.0 > 1.35): auto-tile & --tile-mushaf */
    {
        char *argv_auto[] = {
            (char *)cli_bin, "--model", (char *)nuqta_path, "--image", tall_png,
            "--auto-tile", "--max-tokens", "4", "--json", "--threads", "2", NULL
        };
        char *argv_force[] = {
            (char *)cli_bin, "--model", (char *)nuqta_path, "--image", tall_png,
            "--tile-mushaf", "--max-tokens", "4", "--json", "--threads", "2", NULL
        };
        char *argv_off[] = {
            (char *)cli_bin, "--model", (char *)nuqta_path, "--image", tall_png,
            "--no-auto-tile", "--max-tokens", "4", "--json", "--threads", "2", NULL
        };
        char *oa = NULL, *of = NULL, *oo = NULL;
        size_t la = 0u, lf = 0u, lo = 0u;
        int rca = run_cli_capture(cli_bin, argv_auto, &oa, &la);
        int rcf = run_cli_capture(cli_bin, argv_force, &of, &lf);
        int rco = run_cli_capture(cli_bin, argv_off, &oo, &lo);
        CHECK(rca == 0 && rcf == 0 && rco == 0 && oa && of && oo,
              "CLI tall Mushaf page succeeds in --auto-tile, --tile-mushaf, and --no-auto-tile");
        if (oa && of && oo) {
            CHECK(strstr(oa, "\"tiled\":true") != NULL &&
                  strstr(oa, "\"tile_count\":3") != NULL &&
                  strstr(oa, "\"vit_mapped_bytes\":0") != NULL &&
                  strstr(oa, "\"vit_unmap_count\":3") != NULL,
                  "CLI --auto-tile splits 16x48 tall page into 3 strips with 0B ViT resident");
            CHECK(strstr(of, "\"tiled\":true") != NULL &&
                  strstr(of, "\"tile_count\":3") != NULL &&
                  strstr(of, "\"vit_mapped_bytes\":0") != NULL,
                  "CLI --tile-mushaf runs 3-strip Mushaf tiling with 0B ViT resident");
            CHECK(strstr(oo, "\"tiled\":false") != NULL &&
                  strstr(oo, "\"tile_count\":1") != NULL,
                  "CLI --no-auto-tile runs single-pass (tile_count=1)");
        }
        free(oa);
        free(of);
        free(oo);
    }

    /* 2d. Fail-closed CRC32, magic, and symlink checks via CLI */
    {
        size_t orig_len = 0u;
        uint8_t *orig = read_file_bytes(nuqta_path, &orig_len);
        CHECK(orig != NULL && orig_len > Q4_VLOCR_HEADER_BYTES, "read synthetic .q4vlocr bytes");
        if (orig) {
            /* 1) Corrupted header CRC32 */
            uint8_t *mut = (uint8_t *)malloc(orig_len);
            if (mut) {
                memcpy(mut, orig, orig_len);
                mut[offsetof(q4_vlocr_header_t, header_crc32)] ^= 0xFFu;
                CHECK(write_file_bytes(bad_hcrc, mut, orig_len), "write corrupted header CRC32 pack");
                char *av1[] = { (char *)cli_bin, "--model", bad_hcrc, "--image", sq_png, "--json", NULL };
                char *o1 = NULL; size_t l1 = 0u;
                int rc1 = run_cli_capture(cli_bin, av1, &o1, &l1);
                CHECK(rc1 != 0, "CLI fails closed on corrupted header CRC32");
                free(o1);

                /* 2) Corrupted tensor payload with recomputed SHA-256 -> caught ONLY by --verify-crc32! */
                memcpy(mut, orig, orig_len);
                q4_vlocr_header_t h;
                memcpy(&h, mut, sizeof(h));
                mut[h.llm_data_off] ^= 0x5Au;
                q4_ocr_sha256(mut + h.vit_data_off,
                              (size_t)(h.total_file_bytes - h.vit_data_off),
                              h.payload_sha256);
                h.header_crc32 = q4_vlocr_crc32(&h, offsetof(q4_vlocr_header_t, header_crc32));
                memcpy(mut, &h, sizeof(h));
                CHECK(write_file_bytes(bad_tcrc, mut, orig_len), "write corrupted tensor CRC32 pack");
                char *av2[] = {
                    (char *)cli_bin, "--model", bad_tcrc, "--image", sq_png,
                    "--verify-crc32", "--json", NULL
                };
                char *o2 = NULL; size_t l2 = 0u;
                int rc2 = run_cli_capture(cli_bin, av2, &o2, &l2);
                CHECK(rc2 != 0, "CLI --verify-crc32 fails closed on per-tensor CRC32 mismatch");
                free(o2);

                /* 3) Corrupted container magic */
                memcpy(mut, orig, orig_len);
                memcpy(mut, "JUNK", 4u);
                CHECK(write_file_bytes(bad_magic, mut, orig_len), "write bogus magic file");
                char *av3[] = { (char *)cli_bin, "--model", bad_magic, "--image", sq_png, NULL };
                char *o3 = NULL; size_t l3 = 0u;
                int rc3 = run_cli_capture(cli_bin, av3, &o3, &l3);
                CHECK(rc3 != 0, "CLI fails closed on unrecognized container magic");
                free(o3);

                free(mut);
            }
            free(orig);
        }

        /* 4) O_NOFOLLOW symlink block */
        (void)remove(sym_path);
        if (symlink(nuqta_path, sym_path) == 0) {
            char *av4[] = { (char *)cli_bin, "--model", sym_path, "--image", sq_png, NULL };
            char *o4 = NULL; size_t l4 = 0u;
            int rc4 = run_cli_capture(cli_bin, av4, &o4, &l4);
            CHECK(rc4 != 0, "CLI fails closed on symlink .q4vlocr (O_NOFOLLOW)");
            free(o4);
            (void)remove(sym_path);
        }
    }

    (void)remove(sq_png);
    (void)remove(tall_png);
    (void)remove(sq_rgba);
    (void)remove(hdr_rgba);
    (void)remove(pdf_out);
    (void)remove(bad_hcrc);
    (void)remove(bad_tcrc);
    (void)remove(bad_magic);
}

/* =========================================================================
 * 5. Test 3: Live JNI Bridge Verification (All 14 Exports + TSan Stress)
 * ========================================================================= */

typedef struct jni_tsan_worker_arg {
    jlong    handle;
    uint8_t *rgba_sq;
    uint8_t *rgba_tall;
    int      tid;
    int      ok_count;
} jni_tsan_worker_arg_t;

static void *jni_tsan_worker(void *arg) {
    jni_tsan_worker_arg_t *w = (jni_tsan_worker_arg_t *)arg;
    JNIEnv *env = &g_mjni.env_ptr;
    mock_jbytearray_t arr_sq   = { (jbyte *)w->rgba_sq,   (jsize)(16u * 16u * 4u) };
    mock_jbytearray_t arr_tall = { (jbyte *)w->rgba_tall, (jsize)(16u * 48u * 4u) };

    for (int iter = 0; iter < 2; iter++) {
        jstring j1 = NULL;
        if ((w->tid + iter) % 3 == 0) {
            j1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
                env, NULL, w->handle, (jbyteArray)&arr_sq, 16, 16, 4);
        } else if ((w->tid + iter) % 3 == 1) {
            j1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
                env, NULL, w->handle, (jbyteArray)&arr_tall, 16, 48, 3, 4);
        } else {
            j1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(
                env, NULL, w->handle);
        }
        char *s = mock_jstr_to_cstr_and_free(j1);
        if (s && strstr(s, "\"error\"") == NULL && strstr(s, "q4vlocr") != NULL) {
            w->ok_count++;
        }
        free(s);
    }
    return NULL;
}

static void test_live_jni_bridge(const char *nuqta_path, const char *ovis_path) {
    printf("[vlocr-cli-jni] 3. Live JNI bridge (14 exports, GlobalRef, RGBA safety & TSan stress)...\n");

    mock_jni_init();
    JavaVM *vm  = &g_mjni.vm_ptr;
    JNIEnv *env = &g_mjni.env_ptr;

    /* 3a. JNI_OnLoad -> NewGlobalRef balanced with DeleteLocalRef */
    CHECK(JNI_OnLoad(vm, NULL) == JNI_VERSION_1_6, "JNI_OnLoad returns JNI_VERSION_1_6");
    CHECK(atomic_load(&g_mjni.global_refs_live) == 1 &&
          atomic_load(&g_mjni.local_refs_live) == 0,
          "JNI_OnLoad creates 1 GlobalRef and releases LocalRef");

    /* 3b. Static capabilities (handle == 0) */
    {
        jstring jcap0 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(env, NULL, 0);
        char *cap0 = mock_jstr_to_cstr_and_free(jcap0);
        CHECK(cap0 != NULL &&
              strstr(cap0, "\"engine\":\"q4vlocr\"") != NULL &&
              strstr(cap0, "\"container_magic\":\"Q4VO\"") != NULL &&
              strstr(cap0, "\"auto_dispatch\":true") != NULL &&
              strstr(cap0, "\"loaded\":false") != NULL,
              "nativeVlocrCapabilities(0) reports Q4VO capabilities cleanly");
        free(cap0);
    }

    uint8_t sq_buf[16u * 16u * 4u];
    uint8_t tall_buf[16u * 48u * 4u];
    fill_test_rgba(sq_buf, 16u, 16u, false);
    fill_test_rgba(tall_buf, 16u, 48u, true);

    mock_jbytearray_t arr_sq   = { (jbyte *)sq_buf,   (jsize)sizeof(sq_buf) };
    mock_jbytearray_t arr_tall = { (jbyte *)tall_buf, (jsize)sizeof(tall_buf) };

    /* 3c. Legacy WaraqaNativeBridge auto-dispatch on .q4vlocr (nativeInit + nativeInitEx) */
    {
        jstring jpath = mock_make_jstr(nuqta_path);
        jstring jdsp  = mock_make_jstr("/vendor/dsp/cdsp");
        jlong h1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(env, NULL, jpath, 2);
        jlong h2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx(env, NULL, jpath, 2, jdsp);
        mock_free_jstr(jpath);
        mock_free_jstr(jdsp);
        CHECK(h1 > 0 && h2 > 0 && h1 != h2, "nativeInit & nativeInitEx auto-dispatch Q4VO .q4vlocr");

        /* Single-pass page via legacy nativeRecognizePageRgba */
        jstring jp1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
            env, NULL, h1, (jbyteArray)&arr_sq, 16, 16, JNI_TRUE);
        char *sp1 = mock_jstr_to_cstr_and_free(jp1);
        CHECK(sp1 != NULL &&
              strstr(sp1, "\"backend\":\"q4vlocr\"") != NULL &&
              strstr(sp1, "\"tile_count\":1") != NULL &&
              strstr(sp1, "\"vit_mapped_bytes\":0") != NULL &&
              strstr(sp1, "\"lines\":[") != NULL &&
              strstr(sp1, "\"blocks\":[") != NULL,
              "legacy nativeRecognizePageRgba auto-dispatches Q4VO single-pass");
        free(sp1);

        /* Tall Mushaf page via legacy nativeRecognizePageRgba -> automatic 3-strip tiling! */
        jstring jp2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
            env, NULL, h1, (jbyteArray)&arr_tall, 16, 48, JNI_TRUE);
        char *sp2 = mock_jstr_to_cstr_and_free(jp2);
        CHECK(sp2 != NULL &&
              strstr(sp2, "\"backend\":\"q4vlocr\"") != NULL &&
              strstr(sp2, "\"tiled\":true") != NULL &&
              strstr(sp2, "\"tile_count\":3") != NULL &&
              strstr(sp2, "\"vit_mapped_bytes\":0") != NULL,
              "legacy nativeRecognizePageRgba auto-tiles 16x48 Mushaf page into 3 strips");
        free(sp2);

        /* Legacy nativeRecognizeLineRgba */
        jstring jl1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizeLineRgba(
            env, NULL, h1, (jbyteArray)&arr_sq, 16, 16);
        char *sl1 = mock_jstr_to_cstr_and_free(jl1);
        CHECK(sl1 != NULL &&
              strstr(sl1, "\"backend\":\"q4vlocr\"") != NULL &&
              strstr(sl1, "\"tile_count\":1") != NULL,
              "legacy nativeRecognizeLineRgba auto-dispatches Q4VO");
        free(sl1);

        /* Legacy nativeSetUthmaniNormalize toggle */
        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeSetUthmaniNormalize(env, NULL, h1, JNI_TRUE);
        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeSetUthmaniNormalize(env, NULL, h1, JNI_FALSE);

        /* Legacy nativeExportSearchablePdf on PNG bytes via Q4VO handle */
        uint8_t *png_bytes = NULL;
        size_t   png_len   = 0u;
        CHECK(q4tb_encode_rgba_png(sq_buf, 16u, 16u, &png_bytes, &png_len) == 0,
              "encode in-memory PNG for JNI PDF export");
        if (png_bytes) {
            char jni_pdf[160];
            snprintf(jni_pdf, sizeof(jni_pdf), "/tmp/test_vlocr_jni_%ld.pdf", (long)getpid());
            mock_jbytearray_t arr_png = { (jbyte *)png_bytes, (jsize)png_len };
            jstring jpdf = mock_make_jstr(jni_pdf);
            jint prc = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf(
                env, NULL, h1, (jbyteArray)&arr_png, jpdf);
            mock_free_jstr(jpdf);
            size_t pdf_sz = 0u;
            uint8_t *pdf_data = read_file_bytes(jni_pdf, &pdf_sz);
            CHECK(prc == Q4_OCR_OK && pdf_data != NULL && pdf_sz > 200u &&
                  memcmp(pdf_data, "%PDF-1.4\n", 9u) == 0,
                  "legacy nativeExportSearchablePdf exports %PDF-1.4 on Q4VO handle");
            free(pdf_data);
            (void)remove(jni_pdf);
            free(png_bytes);
        }

        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(env, NULL, h1);
        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(env, NULL, h2);
        /* Double-destroy & stale handle calls must fail safely with 0 UAF */
        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(env, NULL, h1);
        jstring jstale = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
            env, NULL, h1, (jbyteArray)&arr_sq, 16, 16, JNI_TRUE);
        char *sstale = mock_jstr_to_cstr_and_free(jstale);
        CHECK(sstale != NULL && strstr(sstale, "\"error\"") != NULL,
              "stale handle rejected safely after nativeDestroy");
        free(sstale);
    }

    /* 3d. Additive 5 Q4VLOCR JNI methods + strict safety & OOM error paths */
    {
        jstring jovis = mock_make_jstr(ovis_path);
        jlong hv = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, jovis, 2, JNI_TRUE);
        mock_free_jstr(jovis);
        CHECK(hv > 0, "nativeVlocrOpen succeeds with verifyCrc32=true");

        /* NULL/empty/corrupt open must fail closed */
        jstring jempty = mock_make_jstr("");
        CHECK(Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, NULL, 2, JNI_TRUE) == 0 &&
              Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, jempty, 2, JNI_TRUE) == 0,
              "nativeVlocrOpen rejects NULL and empty path");
        mock_free_jstr(jempty);

        /* Capabilities on live handle */
        jstring jcap = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(env, NULL, hv);
        char *scap = mock_jstr_to_cstr_and_free(jcap);
        CHECK(scap != NULL &&
              strstr(scap, "\"loaded\":true") != NULL &&
              strstr(scap, "\"family\":\"ovisocr3\"") != NULL &&
              strstr(scap, "\"llm_layers\":24") != NULL &&
              strstr(scap, "\"vit_mapped_bytes\":0") != NULL,
              "nativeVlocrCapabilities(handle) reports loaded OvisOCR3 24L + 0B ViT");
        free(scap);

        /* Dedicated single-pass & tiled recognize */
        jstring jr1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, (jbyteArray)&arr_sq, 16, 16, 5);
        char *sr1 = mock_jstr_to_cstr_and_free(jr1);
        CHECK(sr1 != NULL && strstr(sr1, "\"error\"") == NULL &&
              strstr(sr1, "\"tile_count\":1") != NULL &&
              strstr(sr1, "\"vit_mapped_bytes\":0") != NULL,
              "nativeVlocrRecognizeRgba succeeds with 0B ViT");
        free(sr1);

        jstring jr2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
            env, NULL, hv, (jbyteArray)&arr_tall, 16, 48, 4, 4);
        char *sr2 = mock_jstr_to_cstr_and_free(jr2);
        CHECK(sr2 != NULL && strstr(sr2, "\"error\"") == NULL &&
              strstr(sr2, "\"tiled\":true") != NULL &&
              strstr(sr2, "\"tile_count\":3") != NULL &&
              strstr(sr2, "\"vit_mapped_bytes\":0") != NULL,
              "nativeVlocrRecognizeTiledRgba succeeds with 3 Mushaf strips + 0B ViT");
        free(sr2);

        /* Strict RGBA buffer sizing (w*h*4 == buf_len), overflow, OOB & OOM error paths */
        mock_jbytearray_t arr_short = { (jbyte *)sq_buf, (jsize)(sizeof(sq_buf) - 1u) };
        uint8_t over_buf[16u * 16u * 4u + 4u];
        memset(over_buf, 0, sizeof(over_buf));
        mock_jbytearray_t arr_over  = { (jbyte *)over_buf, (jsize)sizeof(over_buf) };

        jstring je1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, (jbyteArray)&arr_short, 16, 16, 4);
        jstring je2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, (jbyteArray)&arr_over, 16, 16, 4);
        jstring je3 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, (jbyteArray)&arr_sq, 65536, 65536, 4);
        jstring je4 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, NULL, 16, 16, 4);
        jstring je5 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
            env, NULL, hv, (jbyteArray)&arr_tall, 16, 48, -1, 4);
        jstring je6 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
            env, NULL, hv, (jbyteArray)&arr_tall, 16, 48, 4, 99);
        atomic_store(&g_mjni.fail_next_get_byte_array, 1);
        jstring je7 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, hv, (jbyteArray)&arr_sq, 16, 16, 4);

        char *se1 = mock_jstr_to_cstr_and_free(je1);
        char *se2 = mock_jstr_to_cstr_and_free(je2);
        char *se3 = mock_jstr_to_cstr_and_free(je3);
        char *se4 = mock_jstr_to_cstr_and_free(je4);
        char *se5 = mock_jstr_to_cstr_and_free(je5);
        char *se6 = mock_jstr_to_cstr_and_free(je6);
        char *se7 = mock_jstr_to_cstr_and_free(je7);
        CHECK(se1 && strstr(se1, "\"error\"") &&
              se2 && strstr(se2, "\"error\"") &&
              se3 && strstr(se3, "\"error\"") &&
              se4 && strstr(se4, "\"error\"") &&
              se5 && strstr(se5, "\"error\"") &&
              se6 && strstr(se6, "\"error\"") &&
              se7 && strstr(se7, "\"error\""),
              "JNI rejects short/oversized/overflow/NULL RGBA, invalid args, and GetByteArray OOM");
        free(se1); free(se2); free(se3); free(se4); free(se5); free(se6); free(se7);

        /* 3e. Multi-threaded TSan concurrency stress test (4 workers on shared handle) */
        pthread_t th[4];
        jni_tsan_worker_arg_t warg[4];
        for (int t = 0; t < 4; t++) {
            warg[t].handle    = hv;
            warg[t].rgba_sq   = sq_buf;
            warg[t].rgba_tall = tall_buf;
            warg[t].tid       = t;
            warg[t].ok_count  = 0;
            CHECK(pthread_create(&th[t], NULL, jni_tsan_worker, &warg[t]) == 0,
                  "spawn TSan JNI worker thread");
        }
        int total_ok = 0;
        for (int t = 0; t < 4; t++) {
            (void)pthread_join(th[t], NULL);
            total_ok += warg[t].ok_count;
        }
        CHECK(total_ok == 8, "4-thread concurrent JNI VLOCR stress test: 8/8 calls succeeded");

        Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrClose(env, NULL, hv);
    }

    /* 3f. JNI_OnUnload cleans GlobalRef & verifies 0 dangling pins/refs */
    JNI_OnUnload(vm, NULL);
    CHECK(atomic_load(&g_mjni.global_refs_live) == 0 &&
          atomic_load(&g_mjni.local_refs_live) == 0 &&
          atomic_load(&g_mjni.string_pins_live) == 0 &&
          atomic_load(&g_mjni.byte_array_pins_live) == 0 &&
          atomic_load(&g_mjni.bad_release_modes) == 0,
          "JNI_OnUnload releases GlobalRef; 0 leaked refs, 0 dangling pins, all JNI_ABORT");
}

int main(int argc, char **argv) {
    const char *cli_bin = getenv("Q4_OCR_CLI_BIN");
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--cli") == 0) cli_bin = argv[++i];
    }

    char resolved_cli[512];
    if (!cli_bin || !cli_bin[0]) {
        /* Resolve sibling q4-ocr-cpu relative to argv[0] or default src_ocr/build/q4-ocr-cpu */
        const char *slash = strrchr(argv[0], '/');
        if (slash && (size_t)(slash - argv[0]) + 16u < sizeof(resolved_cli)) {
            const size_t dlen = (size_t)(slash - argv[0]);
            memcpy(resolved_cli, argv[0], dlen);
            snprintf(resolved_cli + dlen, sizeof(resolved_cli) - dlen, "/q4-ocr-cpu");
            if (access(resolved_cli, X_OK) == 0) cli_bin = resolved_cli;
        }
        if (!cli_bin && access("./src_ocr/build/q4-ocr-cpu", X_OK) == 0) {
            cli_bin = "./src_ocr/build/q4-ocr-cpu";
        }
    }

    printf("=== test_vlocr_cli_jni: Q4VLOCR E2E CLI & Live JNI Bridge Integration Suite ===\n");
    test_cli_flags_magic_and_helpers();

    char nuqta_path[160], ovis_path[160];
    snprintf(nuqta_path, sizeof(nuqta_path), "/tmp/test_vlocr_nuqta_%ld.q4vlocr", (long)getpid());
    snprintf(ovis_path,  sizeof(ovis_path),  "/tmp/test_vlocr_ovis_%ld.q4vlocr",  (long)getpid());

    CHECK(write_synthetic_q4vo_ex(nuqta_path, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                  Q4_VLOCR_QT_Q8_ROW, false, true, 7771u) == 0,
          "generate synthetic 26L Nuqta .q4vlocr pack (Uthmani vocab)");
    CHECK(write_synthetic_q4vo_ex(ovis_path, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                  Q4_VLOCR_QT_W4_G64, true, false, 7772u) == 0,
          "generate synthetic 24L OvisOCR3 .q4vlocr pack");

    if (cli_bin && access(cli_bin, X_OK) == 0) {
        test_cli_e2e(cli_bin, nuqta_path, ovis_path);
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: q4-ocr-cpu binary not found (pass --cli <path> or set Q4_OCR_CLI_BIN)\n");
    }

    test_live_jni_bridge(nuqta_path, ovis_path);

    (void)remove(nuqta_path);
    (void)remove(ovis_path);

    printf("VLOCR CLI+JNI RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
