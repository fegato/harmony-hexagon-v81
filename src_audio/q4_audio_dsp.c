/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_dsp.c — Pure-C11 Zero-Dep Audio DSP Front-End & Vocoder Primitives:
 *   - RIFF PCM16/F32 WAV Reader & PCM16 Writer + Windowed-Sinc Resampler
 *   - Exact Radix-2 & Bluestein Chirp-Z FFT / IFFT (arbitrary N including 400 & 1024)
 *   - Periodic-Hann Center-Reflect STFT & Overlap-Add ISTFT (> 120 dB SNR)
 *   - 128-bin Whisper/Qwen3 log-Mel (16 kHz, n_fft=400, hop=160)
 *   - 100-bin Vocos log-Mel (24 kHz, n_fft=1024, hop=256)
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * 1. RIFF WAV Reader (PCM8/16/24/32 & IEEE Float32 -> Mono FP32) & Writer
 * ========================================================================= */

static uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void wr_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

int q4_aud_wav_read_mono(const char *path, q4_aud_wav_t *out_wav) {
    if (!path || !path[0] || !out_wav) return Q4_AUD_ERR_ARG;
    memset(out_wav, 0, sizeof(*out_wav));

    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_AUD_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_AUD_ERR_IO; }
    long fsz_l = ftell(fp);
    if (fsz_l < 44L || fsz_l > 512L * 1024L * 1024L) { fclose(fp); return Q4_AUD_ERR_FORMAT; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return Q4_AUD_ERR_IO; }

    const size_t fsz = (size_t)fsz_l;
    uint8_t *raw = (uint8_t *)malloc(fsz);
    if (!raw) { fclose(fp); return Q4_AUD_ERR_OOM; }
    if (fread(raw, 1u, fsz, fp) != fsz) { free(raw); fclose(fp); return Q4_AUD_ERR_IO; }
    fclose(fp);

    if (memcmp(raw, "RIFF", 4u) != 0 || memcmp(raw + 8u, "WAVE", 4u) != 0) {
        free(raw);
        return Q4_AUD_ERR_FORMAT;
    }

    bool     have_fmt = false;
    bool     have_dat = false;
    uint16_t audio_fmt = 0u;
    uint16_t n_ch = 0u;
    uint32_t sr = 0u;
    uint16_t bps = 0u;
    const uint8_t *data_ptr = NULL;
    size_t         data_len = 0u;

    size_t off = 12u;
    while (off + 8u <= fsz) {
        const uint8_t *ch_id = raw + off;
        const uint32_t ch_sz = rd_le32(raw + off + 4u);
        off += 8u;
        if (ch_sz > fsz - off) {
            if (memcmp(ch_id, "data", 4u) == 0) {
                /* Tolerate slightly truncated streaming WAV data size header */
                data_ptr = raw + off;
                data_len = fsz - off;
                have_dat = true;
            }
            break;
        }
        if (memcmp(ch_id, "fmt ", 4u) == 0 && ch_sz >= 16u) {
            audio_fmt = rd_le16(raw + off + 0u);
            n_ch      = rd_le16(raw + off + 2u);
            sr        = rd_le32(raw + off + 4u);
            bps       = rd_le16(raw + off + 14u);
            if (audio_fmt == 0xFFFEu && ch_sz >= 40u) {
                /* WAVE_FORMAT_EXTENSIBLE: subformat code is first 2 bytes of GUID at +24 */
                audio_fmt = rd_le16(raw + off + 24u);
            }
            have_fmt = true;
        } else if (memcmp(ch_id, "data", 4u) == 0) {
            data_ptr = raw + off;
            data_len = (size_t)ch_sz;
            have_dat = true;
        }
        off += (size_t)ch_sz + ((size_t)ch_sz & 1u);
    }

    if (!have_fmt || !have_dat || n_ch == 0u || n_ch > 8u || sr < 4000u || sr > 192000u) {
        free(raw);
        return Q4_AUD_ERR_FORMAT;
    }
    const size_t bytes_per_sample = (size_t)bps / 8u;
    if ((audio_fmt == 1u && bps != 8u && bps != 16u && bps != 24u && bps != 32u) ||
        (audio_fmt == 3u && bps != 32u) ||
        (audio_fmt != 1u && audio_fmt != 3u) ||
        bytes_per_sample == 0u) {
        free(raw);
        return Q4_AUD_ERR_UNSUP;
    }

    const size_t frame_bytes = bytes_per_sample * (size_t)n_ch;
    const size_t n_frames = data_len / frame_bytes;
    if (n_frames == 0u) {
        free(raw);
        return Q4_AUD_ERR_FORMAT;
    }
    float *pcm = (float *)malloc(n_frames * sizeof(float));
    if (!pcm) {
        free(raw);
        return Q4_AUD_ERR_OOM;
    }

    const float inv_ch = 1.0f / (float)n_ch;
    for (size_t i = 0u; i < n_frames; i++) {
        const uint8_t *fp_i = data_ptr + i * frame_bytes;
        float sum = 0.0f;
        for (uint16_t c = 0u; c < n_ch; c++) {
            const uint8_t *sp = fp_i + (size_t)c * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 3u) {
                memcpy(&v, sp, 4u);
                if (!isfinite(v)) v = 0.0f;
            } else if (bps == 16u) {
                int16_t s16 = (int16_t)rd_le16(sp);
                v = (float)s16 / 32768.0f;
            } else if (bps == 8u) {
                v = ((float)sp[0] - 128.0f) / 128.0f;
            } else if (bps == 24u) {
                int32_t s24 = (int32_t)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16));
                if (s24 & 0x00800000) s24 |= (int32_t)0xFF000000u;
                v = (float)s24 / 8388608.0f;
            } else if (bps == 32u) {
                int32_t s32 = (int32_t)rd_le32(sp);
                v = (float)((double)s32 / 2147483648.0);
            }
            sum += v;
        }
        float avg = sum * inv_ch;
        pcm[i] = isfinite(avg) ? avg : 0.0f;
    }
    free(raw);

    out_wav->samples     = pcm;
    out_wav->n_samples   = n_frames;
    out_wav->sample_rate = sr;
    return Q4_AUD_OK;
}

int q4_aud_wav_write_pcm16(const char *path,
                           const float *samples,
                           size_t n_samples,
                           uint32_t sample_rate) {
    if (!path || !path[0] || !samples || n_samples == 0u || sample_rate < 4000u) {
        return Q4_AUD_ERR_ARG;
    }
    if (n_samples > (size_t)0x3FFFFFFFu) return Q4_AUD_ERR_ARG;
    const uint32_t data_bytes = (uint32_t)(n_samples * 2u);
    uint8_t hdr[44];
    memcpy(hdr + 0u,  "RIFF", 4u);
    wr_le32(hdr + 4u, 36u + data_bytes);
    memcpy(hdr + 8u,  "WAVE", 4u);
    memcpy(hdr + 12u, "fmt ", 4u);
    wr_le32(hdr + 16u, 16u);                  /* PCM fmt chunk size */
    wr_le16(hdr + 20u, 1u);                   /* PCM format */
    wr_le16(hdr + 22u, 1u);                   /* mono */
    wr_le32(hdr + 24u, sample_rate);
    wr_le32(hdr + 28u, sample_rate * 2u);     /* byte rate */
    wr_le16(hdr + 32u, 2u);                   /* block align */
    wr_le16(hdr + 34u, 16u);                  /* bits per sample */
    memcpy(hdr + 36u, "data", 4u);
    wr_le32(hdr + 40u, data_bytes);

    int16_t *pcm16 = (int16_t *)malloc(n_samples * sizeof(int16_t));
    if (!pcm16) return Q4_AUD_ERR_OOM;
    for (size_t i = 0u; i < n_samples; i++) {
        float v = samples[i];
        if (!isfinite(v)) v = 0.0f;
        if (v < -1.0f) v = -1.0f;
        if (v >  1.0f) v =  1.0f;
        long q = lrintf(v * 32767.0f);
        if (q < -32768L) q = -32768L;
        if (q >  32767L) q =  32767L;
        pcm16[i] = (int16_t)q;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(pcm16); return Q4_AUD_ERR_IO; }
    bool ok = (fwrite(hdr, 1u, 44u, fp) == 44u &&
               fwrite(pcm16, 2u, n_samples, fp) == n_samples);
    fclose(fp);
    free(pcm16);
    return ok ? Q4_AUD_OK : Q4_AUD_ERR_IO;
}

int q4_aud_resample_linear(const float *in,
                           size_t n_in,
                           uint32_t sr_in,
                           uint32_t sr_out,
                           float **out_samples,
                           size_t *out_n) {
    if (!in || n_in == 0u || sr_in == 0u || sr_out == 0u || !out_samples || !out_n) {
        return Q4_AUD_ERR_ARG;
    }
    *out_samples = NULL;
    *out_n = 0u;
    if (sr_in == sr_out) {
        float *cp = (float *)malloc(n_in * sizeof(float));
        if (!cp) return Q4_AUD_ERR_OOM;
        memcpy(cp, in, n_in * sizeof(float));
        *out_samples = cp;
        *out_n = n_in;
        return Q4_AUD_OK;
    }
    const double ratio = (double)sr_in / (double)sr_out;
    size_t n_o = (size_t)llround((double)n_in / ratio);
    if (n_o == 0u) n_o = 1u;
    float *dst = (float *)malloc(n_o * sizeof(float));
    if (!dst) return Q4_AUD_ERR_OOM;

    /* Fast 2-phase precomputed 25-tap Hann-windowed sinc anti-aliased FIR for exact 3:2
     * downsampling (24 kHz -> 16 kHz speakerphone AEC matched-rate, cutoff = 2/3 = 8 kHz):
     * 0 trig calls per sample (< 0.1 ms/sec) and exact match to general sinc resampler. */
    if ((uint64_t)sr_in * 2ULL == (uint64_t)sr_out * 3ULL) {
        enum { kR = 12, kTaps = 25 };
        float h0[kTaps], h1[kTaps];
        float h0_raw[kTaps], h1_raw[kTaps];
        double s0 = 0.0, s1 = 0.0;
        const double cutoff = 2.0 / 3.0;
        for (int r = -kR; r <= kR; r++) {
            const double d0 = (double)r;
            const double x0 = d0 * cutoff;
            const double sinc0 = (r == 0) ? 1.0 : (sin(M_PI * x0) / (M_PI * x0));
            const double win0  = 0.5 * (1.0 + cos(M_PI * (d0 / (double)(kR + 1))));
            const double w0    = sinc0 * win0;
            h0_raw[r + kR] = (float)w0;
            s0 += w0;

            const double d1 = (double)r - 0.5;
            const double x1 = d1 * cutoff;
            const double sinc1 = sin(M_PI * x1) / (M_PI * x1);
            const double win1  = 0.5 * (1.0 + cos(M_PI * (d1 / (double)(kR + 1))));
            const double w1    = sinc1 * win1;
            h1_raw[r + kR] = (float)w1;
            s1 += w1;
        }
        const float inv_s0 = (float)(1.0 / s0);
        const float inv_s1 = (float)(1.0 / s1);
        for (int t = 0; t < kTaps; t++) {
            h0[t] = h0_raw[t] * inv_s0;
            h1[t] = h1_raw[t] * inv_s1;
        }

        for (size_t i = 0u; i < n_o; i++) {
            const size_t pair = i >> 1;
            const bool   odd  = ((i & 1u) != 0u);
            const ptrdiff_t ic = (ptrdiff_t)(pair * 3u + (odd ? 1u : 0u));
            if (ic >= (ptrdiff_t)kR && (size_t)(ic + kR) < n_in) {
                const float *h = odd ? h1 : h0;
                const float *src = in + (size_t)(ic - kR);
                float acc = 0.0f;
                for (int t = 0; t < kTaps; t++) acc += src[t] * h[t];
                dst[i] = acc;
            } else {
                const float *h = odd ? h1_raw : h0_raw;
                double acc = 0.0, wsum = 0.0;
                for (int r = -kR; r <= kR; r++) {
                    const ptrdiff_t k = ic + r;
                    if (k < 0 || (size_t)k >= n_in) continue;
                    const double w = (double)h[r + kR];
                    acc  += (double)in[k] * w;
                    wsum += w;
                }
                dst[i] = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
            }
        }
        *out_samples = dst;
        *out_n = n_o;
        return Q4_AUD_OK;
    }

    /* Hann-windowed band-limited sinc interpolation (radius 8) for general anti-aliased resampling */
    const double cutoff = (sr_out < sr_in) ? ((double)sr_out / (double)sr_in) : 1.0;
    const int    rad    = (sr_out < sr_in) ? (int)ceil(8.0 / cutoff) : 8;
    const int    max_r  = (rad > 32) ? 32 : rad;
    for (size_t i = 0u; i < n_o; i++) {
        const double center = (double)i * ratio;
        const int    ic     = (int)floor(center);
        double acc  = 0.0;
        double wsum = 0.0;
        for (int k = ic - max_r; k <= ic + max_r; k++) {
            if (k < 0 || (size_t)k >= n_in) continue;
            const double d = (double)k - center;
            const double x = d * cutoff;
            const double s = (fabs(x) < 1e-12) ? 1.0 : (sin(M_PI * x) / (M_PI * x));
            const double u = d / (double)(max_r + 1);
            const double win = (fabs(u) < 1.0) ? (0.5 * (1.0 + cos(M_PI * u))) : 0.0;
            const double w = s * win;
            acc  += (double)in[k] * w;
            wsum += w;
        }
        dst[i] = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
    }
    *out_samples = dst;
    *out_n = n_o;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 2. Pure-C Radix-2, Precomputed Mixed-Radix & Bluestein Chirp-Z FFT / IFFT
 * ========================================================================= */

typedef struct aud_fft_plan_s {
    uint32_t  n;
    uint32_t  r_odd;
    uint32_t  m_pow2;
    int       mode;    /* 0 = radix-2 pow2, 1 = mixed-radix R*M, 2 = Bluestein fallback */
    bool      inverse;
    uint32_t *bitrev;  /* [m_pow2] */
    double   *r2_wr;   /* [m_pow2] precomputed radix-2 stage cos twiddles */
    double   *r2_wi;   /* [m_pow2] precomputed radix-2 stage sin twiddles */
    double   *tw_r;    /* [r_odd * m_pow2] inter-stage cos twiddles (mode 1) */
    double   *tw_i;    /* [r_odd * m_pow2] inter-stage sin twiddles (mode 1) */
    double   *dft_r;   /* [r_odd * r_odd] R-point DFT cos matrix (mode 1) */
    double   *dft_i;   /* [r_odd * r_odd] R-point DFT sin matrix (mode 1) */
    double   *xr;      /* [n] scratch (mode 1) */
    double   *xi;      /* [n] scratch (mode 1) */
    double   *tr;      /* [m_pow2] scratch (mode 0 & 1) */
    double   *ti;      /* [m_pow2] scratch (mode 0 & 1) */
    double   *sr;      /* [m_pow2] row accumulator scratch (mode 1) */
    double   *si;      /* [m_pow2] row accumulator scratch (mode 1) */
} aud_fft_plan_t;

static void aud_fft_plan_free(aud_fft_plan_t *p) {
    if (!p) return;
    free(p->bitrev);
    free(p->r2_wr); free(p->r2_wi);
    free(p->tw_r);  free(p->tw_i);
    free(p->dft_r); free(p->dft_i);
    free(p->xr);    free(p->xi);
    free(p->tr);    free(p->ti);
    free(p->sr);    free(p->si);
    memset(p, 0, sizeof(*p));
}

static void fft_radix2_f64_planned(double *re, double *im, uint32_t m,
                                   const uint32_t *bitrev,
                                   const double *r2_wr, const double *r2_wi,
                                   bool apply_inv_scale) {
    for (uint32_t i = 0u; i < m; i++) {
        const uint32_t j = bitrev[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= m; len <<= 1) {
        const uint32_t half = len >> 1;
        const double *twr = r2_wr + (half - 1u);
        const double *twi = r2_wi + (half - 1u);
        for (uint32_t i = 0u; i < m; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                const uint32_t u = i + j;
                const uint32_t v = u + half;
                const double wr = twr[j];
                const double wi = twi[j];
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
    if (apply_inv_scale) {
        const double inv_m = 1.0 / (double)m;
        for (uint32_t i = 0u; i < m; i++) {
            re[i] *= inv_m;
            im[i] *= inv_m;
        }
    }
}

static int aud_fft_plan_init(aud_fft_plan_t *p, uint32_t n, bool inverse) {
    memset(p, 0, sizeof(*p));
    if (n == 0u) return Q4_AUD_ERR_ARG;
    p->n       = n;
    p->inverse = inverse;
    if (n == 1u) {
        p->mode = 2;
        return Q4_AUD_OK;
    }

    uint32_t r_odd = n;
    while ((r_odd & 1u) == 0u) r_odd >>= 1;
    const uint32_t m_pow2 = n / r_odd;

    if (r_odd == 1u) {
        p->mode   = 0;
        p->r_odd  = 1u;
        p->m_pow2 = n;
    } else if (r_odd <= 31u && m_pow2 >= 8u && (m_pow2 & (m_pow2 - 1u)) == 0u) {
        p->mode   = 1;
        p->r_odd  = r_odd;
        p->m_pow2 = m_pow2;
    } else {
        p->mode = 2;
        return Q4_AUD_OK;
    }

    const uint32_t M = p->m_pow2;
    p->bitrev = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));
    p->r2_wr  = (double *)malloc((size_t)M * sizeof(double));
    p->r2_wi  = (double *)malloc((size_t)M * sizeof(double));
    p->tr     = (double *)malloc((size_t)M * sizeof(double));
    p->ti     = (double *)malloc((size_t)M * sizeof(double));
    if (!p->bitrev || !p->r2_wr || !p->r2_wi || !p->tr || !p->ti) {
        aud_fft_plan_free(p);
        return Q4_AUD_ERR_OOM;
    }

    p->bitrev[0] = 0u;
    for (uint32_t i = 1u, j = 0u; i < M; i++) {
        uint32_t bit = M >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        p->bitrev[i] = j;
    }

    const double sign = inverse ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= M; len <<= 1) {
        const uint32_t half = len >> 1;
        double *twr = p->r2_wr + (half - 1u);
        double *twi = p->r2_wi + (half - 1u);
        const double base = sign * 2.0 * M_PI / (double)len;
        for (uint32_t j = 0u; j < half; j++) {
            const double ang = base * (double)j;
            twr[j] = cos(ang);
            twi[j] = sin(ang);
        }
    }

    if (p->mode == 1) {
        const uint32_t R = p->r_odd;
        p->tw_r  = (double *)malloc((size_t)R * M * sizeof(double));
        p->tw_i  = (double *)malloc((size_t)R * M * sizeof(double));
        p->dft_r = (double *)malloc((size_t)R * R * sizeof(double));
        p->dft_i = (double *)malloc((size_t)R * R * sizeof(double));
        p->xr    = (double *)malloc((size_t)n * sizeof(double));
        p->xi    = (double *)malloc((size_t)n * sizeof(double));
        p->sr    = (double *)malloc((size_t)M * sizeof(double));
        p->si    = (double *)malloc((size_t)M * sizeof(double));
        if (!p->tw_r || !p->tw_i || !p->dft_r || !p->dft_i ||
            !p->xr || !p->xi || !p->sr || !p->si) {
            aud_fft_plan_free(p);
            return Q4_AUD_ERR_OOM;
        }
        for (uint32_t r = 0u; r < R; r++) {
            for (uint32_t km = 0u; km < M; km++) {
                const double ang = sign * 2.0 * M_PI * (double)(r * km) / (double)n;
                p->tw_r[(size_t)r * M + km] = cos(ang);
                p->tw_i[(size_t)r * M + km] = sin(ang);
            }
        }
        const double out_scale = inverse ? (1.0 / (double)n) : 1.0;
        for (uint32_t kr = 0u; kr < R; kr++) {
            for (uint32_t r = 0u; r < R; r++) {
                const double ang = sign * 2.0 * M_PI * (double)((kr * r) % R) / (double)R;
                p->dft_r[(size_t)kr * R + r] = cos(ang) * out_scale;
                p->dft_i[(size_t)kr * R + r] = sin(ang) * out_scale;
            }
        }
    }
    return Q4_AUD_OK;
}

static int aud_fft_plan_exec(aud_fft_plan_t *p, float *re, float *im) {
    if (!p || !re || !im) return Q4_AUD_ERR_ARG;
    const uint32_t n = p->n;
    if (n <= 1u) return Q4_AUD_OK;

    if (p->mode == 0) {
        double *tr = p->tr;
        double *ti = p->ti;
        for (uint32_t i = 0u; i < n; i++) { tr[i] = (double)re[i]; ti[i] = (double)im[i]; }
        fft_radix2_f64_planned(tr, ti, n, p->bitrev, p->r2_wr, p->r2_wi, p->inverse);
        for (uint32_t i = 0u; i < n; i++) { re[i] = (float)tr[i]; im[i] = (float)ti[i]; }
        return Q4_AUD_OK;
    }

    if (p->mode == 1) {
        const uint32_t R = p->r_odd;
        const uint32_t M = p->m_pow2;
        double *xr = p->xr, *xi = p->xi;
        double *tr = p->tr, *ti = p->ti;
        double *sr = p->sr, *si = p->si;

        /* Step 1: R unscaled radix-2 sub-FFTs of length M + precomputed twiddle multiply */
        for (uint32_t r = 0u; r < R; r++) {
            for (uint32_t m = 0u; m < M; m++) {
                const uint32_t idx = m * R + r;
                tr[m] = (double)re[idx];
                ti[m] = (double)im[idx];
            }
            fft_radix2_f64_planned(tr, ti, M, p->bitrev, p->r2_wr, p->r2_wi, false);
            double *xrr = xr + (size_t)r * M;
            double *xii = xi + (size_t)r * M;
            if (r == 0u) {
                memcpy(xrr, tr, (size_t)M * sizeof(double));
                memcpy(xii, ti, (size_t)M * sizeof(double));
            } else {
                const double *twr = p->tw_r + (size_t)r * M;
                const double *twi = p->tw_i + (size_t)r * M;
                for (uint32_t km = 0u; km < M; km++) {
                    const double vr = tr[km], vi = ti[km];
                    const double cw = twr[km], sw = twi[km];
                    xrr[km] = vr * cw - vi * sw;
                    xii[km] = vr * sw + vi * cw;
                }
            }
        }

        /* Step 2: Unit-stride vectorizable R-point DFT across r=0..R-1 for all M bins */
        for (uint32_t kr = 0u; kr < R; kr++) {
            const double *wrr = p->dft_r + (size_t)kr * R;
            const double *wii = p->dft_i + (size_t)kr * R;
            const double w0 = wrr[0]; /* dft_i[kr, 0] == 0.0 */
            for (uint32_t km = 0u; km < M; km++) {
                sr[km] = xr[km] * w0;
                si[km] = xi[km] * w0;
            }
            for (uint32_t r = 1u; r < R; r++) {
                const double wr = wrr[r];
                const double wi = wii[r];
                const double *xrr = xr + (size_t)r * M;
                const double *xii = xi + (size_t)r * M;
                for (uint32_t km = 0u; km < M; km++) {
                    const double a = xrr[km];
                    const double b = xii[km];
                    sr[km] += a * wr - b * wi;
                    si[km] += a * wi + b * wr;
                }
            }
            float *ore = re + (size_t)kr * M;
            float *oim = im + (size_t)kr * M;
            for (uint32_t km = 0u; km < M; km++) {
                ore[km] = (float)sr[km];
                oim[km] = (float)si[km];
            }
        }
        return Q4_AUD_OK;
    }

    return q4_aud_fft_c2c(re, im, n, p->inverse);
}

static void fft_radix2_f64(double *re, double *im, uint32_t n, bool inverse) {
    /* Bit-reversal permutation */
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * M_PI / (double)len;
        const double wlen_r = cos(ang);
        const double wlen_i = sin(ang);
        const uint32_t half = len >> 1;
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                const uint32_t u = i + j;
                const uint32_t v = u + half;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const double nwr = wr * wlen_r - wi * wlen_i;
                const double nwi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
                wi = nwi;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

int q4_aud_fft_c2c(float *re, float *im, uint32_t n, bool inverse) {
    if (!re || !im || n == 0u) return Q4_AUD_ERR_ARG;
    if (n == 1u) return Q4_AUD_OK;

    /* Fast path: exact power-of-2 Radix-2 FFT */
    if ((n & (n - 1u)) == 0u) {
        double *dr = (double *)malloc((size_t)n * sizeof(double));
        double *di = (double *)malloc((size_t)n * sizeof(double));
        if (!dr || !di) { free(dr); free(di); return Q4_AUD_ERR_OOM; }
        for (uint32_t i = 0u; i < n; i++) { dr[i] = (double)re[i]; di[i] = (double)im[i]; }
        fft_radix2_f64(dr, di, n, inverse);
        for (uint32_t i = 0u; i < n; i++) { re[i] = (float)dr[i]; im[i] = (float)di[i]; }
        free(dr); free(di);
        return Q4_AUD_OK;
    }

    /* Fast exact mixed-radix Cooley-Tukey for N = R * M where M is power-of-2 >= 8 and small odd R <= 31
     * (accelerates NeuCodec n_fft=1920 = 15*128 and Whisper n_fft=400 = 25*16 by ~8-10x vs Bluestein!) */
    {
        uint32_t m_pow2 = n;
        uint32_t r_odd  = 1u;
        while ((m_pow2 & 1u) == 0u) m_pow2 >>= 1;
        r_odd  = m_pow2;
        m_pow2 = n / r_odd;
        if (r_odd > 1u && r_odd <= 31u && m_pow2 >= 8u && (m_pow2 & (m_pow2 - 1u)) == 0u) {
            double *xr = (double *)malloc((size_t)n * sizeof(double));
            double *xi = (double *)malloc((size_t)n * sizeof(double));
            double *tr = (double *)malloc((size_t)m_pow2 * sizeof(double));
            double *ti = (double *)malloc((size_t)m_pow2 * sizeof(double));
            double *wr_tab = (double *)malloc((size_t)r_odd * r_odd * sizeof(double));
            double *wi_tab = (double *)malloc((size_t)r_odd * r_odd * sizeof(double));
            if (!xr || !xi || !tr || !ti || !wr_tab || !wi_tab) {
                free(xr); free(xi); free(tr); free(ti); free(wr_tab); free(wi_tab);
                return Q4_AUD_ERR_OOM;
            }
            const double sign = inverse ? 1.0 : -1.0;
            /* Step 1: R sub-FFTs of length M (stride R), unnormalized during inverse */
            for (uint32_t r = 0u; r < r_odd; r++) {
                for (uint32_t m = 0u; m < m_pow2; m++) {
                    tr[m] = (double)re[m * r_odd + r];
                    ti[m] = (double)im[m * r_odd + r];
                }
                fft_radix2_f64(tr, ti, m_pow2, inverse);
                /* Undo radix-2 1/M scaling if inverse so we apply a single exact 1/N at the end */
                const double unscale = inverse ? (double)m_pow2 : 1.0;
                for (uint32_t km = 0u; km < m_pow2; km++) {
                    const double ang = sign * 2.0 * M_PI * (double)(r * km) / (double)n;
                    const double cw = cos(ang), sw = sin(ang);
                    const double vr = tr[km] * unscale;
                    const double vi = ti[km] * unscale;
                    xr[(size_t)r * m_pow2 + km] = vr * cw - vi * sw;
                    xi[(size_t)r * m_pow2 + km] = vr * sw + vi * cw;
                }
            }
            /* Step 2: M small R-point DFTs across r=0..R-1 */
            for (uint32_t kr = 0u; kr < r_odd; kr++) {
                for (uint32_t r = 0u; r < r_odd; r++) {
                    const double ang = sign * 2.0 * M_PI * (double)((kr * r) % r_odd) / (double)r_odd;
                    wr_tab[(size_t)kr * r_odd + r] = cos(ang);
                    wi_tab[(size_t)kr * r_odd + r] = sin(ang);
                }
            }
            const double out_scale = inverse ? (1.0 / (double)n) : 1.0;
            for (uint32_t kr = 0u; kr < r_odd; kr++) {
                const double *wrr = wr_tab + (size_t)kr * r_odd;
                const double *wii = wi_tab + (size_t)kr * r_odd;
                for (uint32_t km = 0u; km < m_pow2; km++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t r = 0u; r < r_odd; r++) {
                        const double a = xr[(size_t)r * m_pow2 + km];
                        const double b = xi[(size_t)r * m_pow2 + km];
                        sr += a * wrr[r] - b * wii[r];
                        si += a * wii[r] + b * wrr[r];
                    }
                    re[kr * m_pow2 + km] = (float)(sr * out_scale);
                    im[kr * m_pow2 + km] = (float)(si * out_scale);
                }
            }
            free(xr); free(xi); free(tr); free(ti); free(wr_tab); free(wi_tab);
            return Q4_AUD_OK;
        }
    }

    /* General N: Exact Bluestein Chirp-Z Transform via M = next_pow2(2*N - 1) */
    if (n == 0u || n > (1u << 27)) return Q4_AUD_ERR_ARG;
    uint32_t m = 1u;
    while (m < 2u * n - 1u) {
        if (m > (1u << 28)) return Q4_AUD_ERR_ARG;
        m <<= 1;
    }
    if (m < n || m < 2u * n - 1u) return Q4_AUD_ERR_ARG;
    double *cr = (double *)malloc((size_t)n * sizeof(double));
    double *ci = (double *)malloc((size_t)n * sizeof(double));
    double *ar = (double *)calloc((size_t)m, sizeof(double));
    double *ai = (double *)calloc((size_t)m, sizeof(double));
    double *br = (double *)calloc((size_t)m, sizeof(double));
    double *bi = (double *)calloc((size_t)m, sizeof(double));
    if (!cr || !ci || !ar || !ai || !br || !bi) {
        free(cr); free(ci); free(ar); free(ai); free(br); free(bi);
        return Q4_AUD_ERR_OOM;
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (uint32_t k = 0u; k < n; k++) {
        /* Avoid precision loss on k^2 by reducing mod 2n */
        const uint64_t k2 = ((uint64_t)k * (uint64_t)k) % (2ULL * (uint64_t)n);
        const double ang = sign * M_PI * (double)k2 / (double)n;
        cr[k] = cos(ang);
        ci[k] = sin(ang);
        ar[k] = (double)re[k] * cr[k] - (double)im[k] * ci[k];
        ai[k] = (double)re[k] * ci[k] + (double)im[k] * cr[k];
    }
    br[0] = cr[0];
    bi[0] = -ci[0];
    for (uint32_t k = 1u; k < n; k++) {
        br[k]     =  cr[k];
        bi[k]     = -ci[k];
        br[m - k] =  cr[k];
        bi[m - k] = -ci[k];
    }
    fft_radix2_f64(ar, ai, m, false);
    fft_radix2_f64(br, bi, m, false);
    for (uint32_t k = 0u; k < m; k++) {
        const double pr = ar[k] * br[k] - ai[k] * bi[k];
        const double pi = ar[k] * bi[k] + ai[k] * br[k];
        ar[k] = pr;
        ai[k] = pi;
    }
    fft_radix2_f64(ar, ai, m, true);
    const double scale = inverse ? (1.0 / (double)n) : 1.0;
    for (uint32_t k = 0u; k < n; k++) {
        const double yr = (ar[k] * cr[k] - ai[k] * ci[k]) * scale;
        const double yi = (ar[k] * ci[k] + ai[k] * cr[k]) * scale;
        re[k] = (float)yr;
        im[k] = (float)yi;
    }
    free(cr); free(ci); free(ar); free(ai); free(br); free(bi);
    return Q4_AUD_OK;
}

/* =========================================================================
 * 3. Periodic-Hann Center-Reflect STFT & Overlap-Add ISTFT
 * ========================================================================= */

static size_t reflect_idx(int64_t idx, size_t len) {
    if (len <= 1u) return 0u;
    const int64_t period = (int64_t)(len - 1u);
    while (idx < 0 || idx > period) {
        if (idx < 0) idx = -idx;
        if (idx > period) idx = 2 * period - idx;
    }
    return (size_t)idx;
}

static void build_periodic_hann(float *win, uint32_t n_fft) {
    for (uint32_t k = 0u; k < n_fft; k++) {
        win[k] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)k / (double)n_fft)));
    }
}

int q4_aud_stft(const float *pcm,
                size_t n_samples,
                uint32_t n_fft,
                uint32_t hop_length,
                bool center_reflect,
                float **out_re,
                float **out_im,
                uint32_t *out_n_frames) {
    if (!pcm || n_samples == 0u || n_fft < 2u || (n_fft & 1u) != 0u ||
        hop_length == 0u || !out_re || !out_im || !out_n_frames) {
        return Q4_AUD_ERR_ARG;
    }
    *out_re = NULL;
    *out_im = NULL;
    *out_n_frames = 0u;

    const size_t pad = center_reflect ? (size_t)(n_fft / 2u) : 0u;
    const size_t pad_len = n_samples + 2u * pad;
    if (pad_len < (size_t)n_fft) return Q4_AUD_ERR_ARG;
    const uint32_t n_frames = (uint32_t)(1u + (pad_len - (size_t)n_fft) / (size_t)hop_length);
    const uint32_t n_bins   = n_fft / 2u + 1u;

    float *padded = (float *)malloc(pad_len * sizeof(float));
    float *win    = (float *)malloc((size_t)n_fft * sizeof(float));
    float *fre    = (float *)malloc((size_t)n_fft * sizeof(float));
    float *fim    = (float *)malloc((size_t)n_fft * sizeof(float));
    float *ore    = (float *)malloc((size_t)n_frames * n_bins * sizeof(float));
    float *oim    = (float *)malloc((size_t)n_frames * n_bins * sizeof(float));
    if (!padded || !win || !fre || !fim || !ore || !oim) {
        free(padded); free(win); free(fre); free(fim); free(ore); free(oim);
        return Q4_AUD_ERR_OOM;
    }

    for (size_t i = 0u; i < pad_len; i++) {
        const int64_t src_i = (int64_t)i - (int64_t)pad;
        padded[i] = pcm[reflect_idx(src_i, n_samples)];
    }
    build_periodic_hann(win, n_fft);

    aud_fft_plan_t plan;
    int rc_plan = aud_fft_plan_init(&plan, n_fft, false);
    if (rc_plan != Q4_AUD_OK) {
        free(padded); free(win); free(fre); free(fim); free(ore); free(oim);
        return rc_plan;
    }

    for (uint32_t f = 0u; f < n_frames; f++) {
        const size_t start = (size_t)f * (size_t)hop_length;
        for (uint32_t k = 0u; k < n_fft; k++) {
            fre[k] = padded[start + k] * win[k];
            fim[k] = 0.0f;
        }
        int rc = aud_fft_plan_exec(&plan, fre, fim);
        if (rc != Q4_AUD_OK) {
            aud_fft_plan_free(&plan);
            free(padded); free(win); free(fre); free(fim); free(ore); free(oim);
            return rc;
        }
        memcpy(ore + (size_t)f * n_bins, fre, (size_t)n_bins * sizeof(float));
        memcpy(oim + (size_t)f * n_bins, fim, (size_t)n_bins * sizeof(float));
    }

    aud_fft_plan_free(&plan);
    free(padded); free(win); free(fre); free(fim);
    *out_re       = ore;
    *out_im       = oim;
    *out_n_frames = n_frames;
    return Q4_AUD_OK;
}

int q4_aud_istft(const float *spec_re,
                 const float *spec_im,
                 uint32_t n_frames,
                 uint32_t n_fft,
                 uint32_t hop_length,
                 bool center_trimmed,
                 size_t target_len,
                 float **out_pcm,
                 size_t *out_n_samples) {
    if (!spec_re || !spec_im || n_frames == 0u || n_fft < 2u || (n_fft & 1u) != 0u ||
        hop_length == 0u || !out_pcm || !out_n_samples) {
        return Q4_AUD_ERR_ARG;
    }
    *out_pcm = NULL;
    *out_n_samples = 0u;

    const uint32_t n_bins   = n_fft / 2u + 1u;
    const size_t   full_len = (size_t)(n_frames - 1u) * (size_t)hop_length + (size_t)n_fft;
    float *win  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *fre  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *fim  = (float *)malloc((size_t)n_fft * sizeof(float));
    double *acc = (double *)calloc(full_len, sizeof(double));
    double *wsq = (double *)calloc(full_len, sizeof(double));
    if (!win || !fre || !fim || !acc || !wsq) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return Q4_AUD_ERR_OOM;
    }
    build_periodic_hann(win, n_fft);

    aud_fft_plan_t plan;
    int rc_plan = aud_fft_plan_init(&plan, n_fft, true);
    if (rc_plan != Q4_AUD_OK) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return rc_plan;
    }

    for (uint32_t f = 0u; f < n_frames; f++) {
        const float *sr = spec_re + (size_t)f * n_bins;
        const float *si = spec_im + (size_t)f * n_bins;
        fre[0] = sr[0];
        fim[0] = 0.0f;
        for (uint32_t k = 1u; k < n_fft / 2u; k++) {
            fre[k]         =  sr[k];
            fim[k]         =  si[k];
            fre[n_fft - k] =  sr[k];
            fim[n_fft - k] = -si[k];
        }
        fre[n_fft / 2u] = sr[n_fft / 2u];
        fim[n_fft / 2u] = 0.0f;

        int rc = aud_fft_plan_exec(&plan, fre, fim);
        if (rc != Q4_AUD_OK) {
            aud_fft_plan_free(&plan);
            free(win); free(fre); free(fim); free(acc); free(wsq);
            return rc;
        }
        const size_t start = (size_t)f * (size_t)hop_length;
        for (uint32_t k = 0u; k < n_fft; k++) {
            const double wk = (double)win[k];
            acc[start + k] += (double)fre[k] * wk;
            wsq[start + k] += wk * wk;
        }
    }
    aud_fft_plan_free(&plan);

    const size_t trim = center_trimmed ? (size_t)(n_fft / 2u) : 0u;
    const size_t max_avail = (full_len > trim) ? (full_len - trim) : 0u;
    size_t out_len = 0u;
    if (target_len > 0u) {
        out_len = (target_len <= max_avail) ? target_len : max_avail;
    } else {
        out_len = (full_len > 2u * trim) ? (full_len - 2u * trim) : 0u;
    }
    if (out_len == 0u) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return Q4_AUD_ERR_FORMAT;
    }
    float *pcm = (float *)malloc(out_len * sizeof(float));
    if (!pcm) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return Q4_AUD_ERR_OOM;
    }
    for (size_t i = 0u; i < out_len; i++) {
        const size_t idx = trim + i;
        pcm[i] = (wsq[idx] > 1e-11) ? (float)(acc[idx] / wsq[idx]) : 0.0f;
    }

    free(win); free(fre); free(fim); free(acc); free(wsq);
    *out_pcm       = pcm;
    *out_n_samples = out_len;
    return Q4_AUD_OK;
}

int q4_aud_istft_same(const float *spec_re,
                      const float *spec_im,
                      uint32_t n_frames,
                      uint32_t n_fft,
                      uint32_t hop_length,
                      float **out_pcm,
                      size_t *out_n_samples) {
    if (!spec_re || !spec_im || n_frames == 0u || n_fft < 2u || (n_fft & 1u) != 0u ||
        hop_length == 0u || hop_length > n_fft || !out_pcm || !out_n_samples) {
        return Q4_AUD_ERR_ARG;
    }
    *out_pcm       = NULL;
    *out_n_samples = 0u;

    const uint32_t n_bins   = n_fft / 2u + 1u;
    const size_t   pad      = (size_t)(n_fft - hop_length) / 2u;
    const size_t   full_len = (size_t)(n_frames - 1u) * (size_t)hop_length + (size_t)n_fft;
    const size_t   out_len  = (full_len > 2u * pad) ? (full_len - 2u * pad) : 0u;
    if (out_len == 0u) return Q4_AUD_ERR_FORMAT;

    float  *win = (float *)malloc((size_t)n_fft * sizeof(float));
    float  *fre = (float *)malloc((size_t)n_fft * sizeof(float));
    float  *fim = (float *)malloc((size_t)n_fft * sizeof(float));
    double *acc = (double *)calloc(full_len, sizeof(double));
    double *wsq = (double *)calloc(full_len, sizeof(double));
    if (!win || !fre || !fim || !acc || !wsq) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return Q4_AUD_ERR_OOM;
    }
    build_periodic_hann(win, n_fft);

    aud_fft_plan_t plan;
    int rc_plan = aud_fft_plan_init(&plan, n_fft, true);
    if (rc_plan != Q4_AUD_OK) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return rc_plan;
    }

    for (uint32_t f = 0u; f < n_frames; f++) {
        const float *sr = spec_re + (size_t)f * n_bins;
        const float *si = spec_im + (size_t)f * n_bins;
        fre[0] = sr[0];
        fim[0] = 0.0f;
        for (uint32_t k = 1u; k < n_fft / 2u; k++) {
            fre[k]         =  sr[k];
            fim[k]         =  si[k];
            fre[n_fft - k] =  sr[k];
            fim[n_fft - k] = -si[k];
        }
        fre[n_fft / 2u] = sr[n_fft / 2u];
        fim[n_fft / 2u] = 0.0f;

        int rc = aud_fft_plan_exec(&plan, fre, fim);
        if (rc != Q4_AUD_OK) {
            aud_fft_plan_free(&plan);
            free(win); free(fre); free(fim); free(acc); free(wsq);
            return rc;
        }
        const size_t start = (size_t)f * (size_t)hop_length;
        for (uint32_t k = 0u; k < n_fft; k++) {
            const double wk = (double)win[k];
            acc[start + k] += (double)fre[k] * wk;
            wsq[start + k] += wk * wk;
        }
    }
    aud_fft_plan_free(&plan);

    float *pcm = (float *)malloc(out_len * sizeof(float));
    if (!pcm) {
        free(win); free(fre); free(fim); free(acc); free(wsq);
        return Q4_AUD_ERR_OOM;
    }
    for (size_t i = 0u; i < out_len; i++) {
        const size_t idx = pad + i;
        pcm[i] = (float)(acc[idx] / (wsq[idx] + 1e-8));
    }

    free(win); free(fre); free(fim); free(acc); free(wsq);
    *out_pcm       = pcm;
    *out_n_samples = out_len;
    return Q4_AUD_OK;
}

static inline int16_t aud_f32_to_pcm16_sample(float v) {
    if (!isfinite(v)) v = 0.0f;
    if (v < -1.0f) v = -1.0f;
    if (v >  1.0f) v =  1.0f;
    long q = lrintf(v * 32767.0f);
    if (q < -32768L) q = -32768L;
    if (q >  32767L) q =  32767L;
    return (int16_t)q;
}

typedef struct aud_pcm16_50hz_streamer_s {
    size_t   total_in;
    size_t   total_out;
    size_t   emitted;
    size_t   chunk_samples;
    uint32_t sr_in;
    uint32_t final_sr;
    int      mode; /* 0 = 1:1 copy, 1 = exact 3:2 25-tap FIR, 2 = general Hann-sinc */
    double   ratio;
    double   cutoff;
    int      max_r;
    float    h0[25];
    float    h1[25];
    float    h0_raw[25];
    float    h1_raw[25];
    int16_t *chunk_buf;
    bool     cancelled;
} aud_pcm16_50hz_streamer_t;

static int aud_streamer_init(aud_pcm16_50hz_streamer_t *st,
                             size_t total_in,
                             uint32_t sr_in,
                             uint32_t target_sr) {
    memset(st, 0, sizeof(*st));
    if (total_in == 0u || sr_in < 4000u) return Q4_AUD_ERR_ARG;
    const uint32_t final_sr = (target_sr >= 4000u) ? target_sr : sr_in;
    size_t chunk_samples = (size_t)(final_sr / 50u);
    if (chunk_samples == 0u) chunk_samples = 1u;

    st->total_in      = total_in;
    st->sr_in         = sr_in;
    st->final_sr      = final_sr;
    st->chunk_samples = chunk_samples;

    if (sr_in == final_sr) {
        st->mode      = 0;
        st->total_out = total_in;
        st->ratio     = 1.0;
    } else {
        st->ratio = (double)sr_in / (double)final_sr;
        size_t n_o = (size_t)llround((double)total_in / st->ratio);
        if (n_o == 0u) n_o = 1u;
        st->total_out = n_o;

        if ((uint64_t)sr_in * 2ULL == (uint64_t)final_sr * 3ULL) {
            st->mode = 1;
            enum { kR = 12, kTaps = 25 };
            double s0 = 0.0, s1 = 0.0;
            const double cutoff = 2.0 / 3.0;
            for (int r = -kR; r <= kR; r++) {
                const double d0 = (double)r;
                const double x0 = d0 * cutoff;
                const double sinc0 = (r == 0) ? 1.0 : (sin(M_PI * x0) / (M_PI * x0));
                const double win0  = 0.5 * (1.0 + cos(M_PI * (d0 / (double)(kR + 1))));
                const double w0    = sinc0 * win0;
                st->h0_raw[r + kR] = (float)w0;
                s0 += w0;

                const double d1 = (double)r - 0.5;
                const double x1 = d1 * cutoff;
                const double sinc1 = sin(M_PI * x1) / (M_PI * x1);
                const double win1  = 0.5 * (1.0 + cos(M_PI * (d1 / (double)(kR + 1))));
                const double w1    = sinc1 * win1;
                st->h1_raw[r + kR] = (float)w1;
                s1 += w1;
            }
            const float inv_s0 = (float)(1.0 / s0);
            const float inv_s1 = (float)(1.0 / s1);
            for (int t = 0; t < kTaps; t++) {
                st->h0[t] = st->h0_raw[t] * inv_s0;
                st->h1[t] = st->h1_raw[t] * inv_s1;
            }
        } else {
            st->mode   = 2;
            st->cutoff = (final_sr < sr_in) ? ((double)final_sr / (double)sr_in) : 1.0;
            int rad    = (final_sr < sr_in) ? (int)ceil(8.0 / st->cutoff) : 8;
            st->max_r  = (rad > 32) ? 32 : rad;
        }
    }

    st->chunk_buf = (int16_t *)malloc(chunk_samples * sizeof(int16_t));
    if (!st->chunk_buf) return Q4_AUD_ERR_OOM;
    return Q4_AUD_OK;
}

static void aud_streamer_free(aud_pcm16_50hz_streamer_t *st) {
    if (!st) return;
    free(st->chunk_buf);
    st->chunk_buf = NULL;
}

static void aud_streamer_pump(aud_pcm16_50hz_streamer_t *st,
                              const float *in_f32,
                              size_t ready_in,
                              q4_pcm_chunk_cb_t cb,
                              void *user) {
    while (!st->cancelled && st->emitted < st->total_out) {
        const size_t rem    = st->total_out - st->emitted;
        const size_t want   = (rem >= st->chunk_samples) ? st->chunk_samples : rem;
        const size_t last_i = st->emitted + want - 1u;

        size_t need_in;
        if (st->mode == 0) {
            need_in = last_i + 1u;
        } else if (st->mode == 1) {
            const size_t last_ic = (last_i >> 1) * 3u + ((last_i & 1u) ? 1u : 0u);
            need_in = last_ic + 13u;
            if (need_in > st->total_in) need_in = st->total_in;
        } else {
            const size_t last_ic = (size_t)floor((double)last_i * st->ratio);
            need_in = last_ic + (size_t)st->max_r + 1u;
            if (need_in > st->total_in) need_in = st->total_in;
        }
        if (ready_in < need_in) break;

        if (st->mode == 0) {
            for (size_t j = 0u; j < want; j++) {
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(in_f32[st->emitted + j]);
            }
        } else if (st->mode == 1) {
            enum { kR = 12, kTaps = 25 };
            for (size_t j = 0u; j < want; j++) {
                const size_t    i    = st->emitted + j;
                const size_t    pair = i >> 1;
                const bool      odd  = ((i & 1u) != 0u);
                const ptrdiff_t ic   = (ptrdiff_t)(pair * 3u + (odd ? 1u : 0u));
                float out_v = 0.0f;
                if (ic >= (ptrdiff_t)kR && (size_t)(ic + kR) < st->total_in) {
                    const float *h   = odd ? st->h1 : st->h0;
                    const float *src = in_f32 + (size_t)(ic - kR);
                    float acc = 0.0f;
                    for (int t = 0; t < kTaps; t++) acc += src[t] * h[t];
                    out_v = acc;
                } else {
                    const float *h = odd ? st->h1_raw : st->h0_raw;
                    double acc = 0.0, wsum = 0.0;
                    for (int r = -kR; r <= kR; r++) {
                        const ptrdiff_t k = ic + r;
                        if (k < 0 || (size_t)k >= st->total_in) continue;
                        const double w = (double)h[r + kR];
                        acc  += (double)in_f32[k] * w;
                        wsum += w;
                    }
                    out_v = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
                }
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(out_v);
            }
        } else {
            for (size_t j = 0u; j < want; j++) {
                const size_t i      = st->emitted + j;
                const double center = (double)i * st->ratio;
                const int    ic     = (int)floor(center);
                double acc = 0.0, wsum = 0.0;
                for (int k = ic - st->max_r; k <= ic + st->max_r; k++) {
                    if (k < 0 || (size_t)k >= st->total_in) continue;
                    const double d   = (double)k - center;
                    const double x   = d * st->cutoff;
                    const double s   = (fabs(x) < 1e-12) ? 1.0 : (sin(M_PI * x) / (M_PI * x));
                    const double u   = d / (double)(st->max_r + 1);
                    const double win = (fabs(u) < 1.0) ? (0.5 * (1.0 + cos(M_PI * u))) : 0.0;
                    const double w   = s * win;
                    acc  += (double)in_f32[k] * w;
                    wsum += w;
                }
                const float out_v = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(out_v);
            }
        }

        const bool is_final = (st->emitted + want == st->total_out);
        st->emitted += want;
        if (!cb(st->chunk_buf, want, st->final_sr, is_final, user)) {
            st->cancelled = true;
            break;
        }
    }
}

int q4_aud_istft_same_stream_pcm16(const float *spec_re,
                                   const float *spec_im,
                                   uint32_t n_frames,
                                   uint32_t n_fft,
                                   uint32_t hop_length,
                                   uint32_t src_sample_rate,
                                   uint32_t target_sample_rate,
                                   q4_pcm_chunk_cb_t cb,
                                   void *user,
                                   size_t *out_emitted_samples,
                                   uint32_t *out_final_sr,
                                   bool *out_cancelled) {
    if (out_emitted_samples) *out_emitted_samples = 0u;
    if (out_final_sr)        *out_final_sr        = 0u;
    if (out_cancelled)       *out_cancelled       = false;
    if (!spec_re || !spec_im || n_frames == 0u || n_fft < 2u || (n_fft & 1u) != 0u ||
        hop_length == 0u || hop_length > n_fft || src_sample_rate < 4000u || !cb) {
        return Q4_AUD_ERR_ARG;
    }

    const uint32_t n_bins   = n_fft / 2u + 1u;
    const size_t   pad      = (size_t)(n_fft - hop_length) / 2u;
    const size_t   full_len = (size_t)(n_frames - 1u) * (size_t)hop_length + (size_t)n_fft;
    const size_t   out_len  = (full_len > 2u * pad) ? (full_len - 2u * pad) : 0u;
    if (out_len == 0u) return Q4_AUD_ERR_FORMAT;

    aud_pcm16_50hz_streamer_t st;
    int rc = aud_streamer_init(&st, out_len, src_sample_rate, target_sample_rate);
    if (rc != Q4_AUD_OK) return rc;

    float  *win = (float  *)malloc((size_t)n_fft * sizeof(float));
    float  *fre = (float  *)malloc((size_t)n_fft * sizeof(float));
    float  *fim = (float  *)malloc((size_t)n_fft * sizeof(float));
    double *acc = (double *)calloc(full_len, sizeof(double));
    double *wsq = (double *)calloc(full_len, sizeof(double));
    float  *pcm = (float  *)malloc(out_len * sizeof(float));
    if (!win || !fre || !fim || !acc || !wsq || !pcm) {
        free(win); free(fre); free(fim); free(acc); free(wsq); free(pcm);
        aud_streamer_free(&st);
        return Q4_AUD_ERR_OOM;
    }
    build_periodic_hann(win, n_fft);

    aud_fft_plan_t plan;
    rc = aud_fft_plan_init(&plan, n_fft, true);
    if (rc != Q4_AUD_OK) {
        free(win); free(fre); free(fim); free(acc); free(wsq); free(pcm);
        aud_streamer_free(&st);
        return rc;
    }

    size_t finalized = 0u;
    for (uint32_t f = 0u; f < n_frames && rc == Q4_AUD_OK && !st.cancelled; f++) {
        const float *sr = spec_re + (size_t)f * n_bins;
        const float *si = spec_im + (size_t)f * n_bins;
        fre[0] = sr[0];
        fim[0] = 0.0f;
        for (uint32_t k = 1u; k < n_fft / 2u; k++) {
            fre[k]         =  sr[k];
            fim[k]         =  si[k];
            fre[n_fft - k] =  sr[k];
            fim[n_fft - k] = -si[k];
        }
        fre[n_fft / 2u] = sr[n_fft / 2u];
        fim[n_fft / 2u] = 0.0f;

        rc = aud_fft_plan_exec(&plan, fre, fim);
        if (rc != Q4_AUD_OK) break;

        const size_t start = (size_t)f * (size_t)hop_length;
        for (uint32_t k = 0u; k < n_fft; k++) {
            const double wk = (double)win[k];
            acc[start + k] += (double)fre[k] * wk;
            wsq[start + k] += wk * wk;
        }

        /* Finalize all output samples that will never be touched by frame f+1..n_frames-1 */
        size_t ready_end = finalized;
        if (f + 1u == n_frames) {
            ready_end = out_len;
        } else {
            const size_t next_start = (size_t)(f + 1u) * (size_t)hop_length;
            if (next_start > pad) {
                ready_end = next_start - pad;
                if (ready_end > out_len) ready_end = out_len;
            }
        }
        for (size_t i = finalized; i < ready_end; i++) {
            const size_t idx = pad + i;
            float v = (float)(acc[idx] / (wsq[idx] + 1e-8));
            if (!isfinite(v)) v = 0.0f;
            else if (v < -1.0f) v = -1.0f;
            else if (v >  1.0f) v =  1.0f;
            pcm[i] = v;
        }
        finalized = ready_end;

        /* Stream every newly available 20 ms (50 Hz) PCM16 chunk immediately */
        aud_streamer_pump(&st, pcm, finalized, cb, user);
    }

    if (out_emitted_samples) *out_emitted_samples = st.emitted;
    if (out_final_sr)        *out_final_sr        = st.final_sr;
    if (out_cancelled)       *out_cancelled       = st.cancelled;

    aud_fft_plan_free(&plan);
    free(win); free(fre); free(fim); free(acc); free(wsq); free(pcm);
    aud_streamer_free(&st);
    return rc;
}

int q4_aud_stream_f32_pcm16_50hz(const float *pcm_f32,
                                 size_t n_in,
                                 uint32_t src_sample_rate,
                                 uint32_t target_sample_rate,
                                 q4_pcm_chunk_cb_t cb,
                                 void *user,
                                 size_t *out_emitted_samples,
                                 uint32_t *out_final_sr,
                                 bool *out_cancelled) {
    if (out_emitted_samples) *out_emitted_samples = 0u;
    if (out_final_sr)        *out_final_sr        = 0u;
    if (out_cancelled)       *out_cancelled       = false;
    if (!pcm_f32 || n_in == 0u || src_sample_rate < 4000u || !cb) {
        return Q4_AUD_ERR_ARG;
    }

    aud_pcm16_50hz_streamer_t st;
    int rc = aud_streamer_init(&st, n_in, src_sample_rate, target_sample_rate);
    if (rc != Q4_AUD_OK) return rc;

    aud_streamer_pump(&st, pcm_f32, n_in, cb, user);

    if (out_emitted_samples) *out_emitted_samples = st.emitted;
    if (out_final_sr)        *out_final_sr        = st.final_sr;
    if (out_cancelled)       *out_cancelled       = st.cancelled;

    aud_streamer_free(&st);
    return Q4_AUD_OK;
}

struct q4_aud_inc_streamer_s {
    uint32_t          sr_in;
    uint32_t          final_sr;
    size_t            chunk_samples;
    int               mode; /* 0 = 1:1 copy, 1 = exact 3:2 25-tap FIR, 2 = general Hann-sinc */
    double            ratio;
    double            cutoff;
    int               max_r;
    float             h0[25];
    float             h1[25];
    float             h0_raw[25];
    float             h1_raw[25];
    q4_pcm_chunk_cb_t cb;
    void             *user;
    int16_t          *chunk_buf;
    float            *in_buf;
    size_t            in_cap;
    size_t            in_len;
    size_t            in_base_idx; /* global sample index of in_buf[0] */
    size_t            emitted;     /* global output sample count emitted so far */
    bool              cancelled;
    bool              finished;
};

q4_aud_inc_streamer_t *q4_aud_inc_streamer_create(uint32_t src_sample_rate,
                                                  uint32_t target_sample_rate,
                                                  q4_pcm_chunk_cb_t cb,
                                                  void *user) {
    if (src_sample_rate < 4000u || !cb) return NULL;
    q4_aud_inc_streamer_t *st = (q4_aud_inc_streamer_t *)calloc(1u, sizeof(*st));
    if (!st) return NULL;

    const uint32_t final_sr = (target_sample_rate >= 4000u) ? target_sample_rate : src_sample_rate;
    size_t chunk_samples = (size_t)(final_sr / 50u);
    if (chunk_samples == 0u) chunk_samples = 1u;

    st->sr_in         = src_sample_rate;
    st->final_sr      = final_sr;
    st->chunk_samples = chunk_samples;
    st->cb            = cb;
    st->user          = user;

    if (src_sample_rate == final_sr) {
        st->mode  = 0;
        st->ratio = 1.0;
        st->max_r = 0;
    } else {
        st->ratio = (double)src_sample_rate / (double)final_sr;
        if ((uint64_t)src_sample_rate * 2ULL == (uint64_t)final_sr * 3ULL) {
            st->mode  = 1;
            st->max_r = 12;
            enum { kR = 12, kTaps = 25 };
            double s0 = 0.0, s1 = 0.0;
            const double cutoff = 2.0 / 3.0;
            for (int r = -kR; r <= kR; r++) {
                const double d0 = (double)r;
                const double x0 = d0 * cutoff;
                const double sinc0 = (r == 0) ? 1.0 : (sin(M_PI * x0) / (M_PI * x0));
                const double win0  = 0.5 * (1.0 + cos(M_PI * (d0 / (double)(kR + 1))));
                const double w0    = sinc0 * win0;
                st->h0_raw[r + kR] = (float)w0;
                s0 += w0;

                const double d1 = (double)r - 0.5;
                const double x1 = d1 * cutoff;
                const double sinc1 = sin(M_PI * x1) / (M_PI * x1);
                const double win1  = 0.5 * (1.0 + cos(M_PI * (d1 / (double)(kR + 1))));
                const double w1    = sinc1 * win1;
                st->h1_raw[r + kR] = (float)w1;
                s1 += w1;
            }
            const float inv_s0 = (float)(1.0 / s0);
            const float inv_s1 = (float)(1.0 / s1);
            for (int t = 0; t < kTaps; t++) {
                st->h0[t] = st->h0_raw[t] * inv_s0;
                st->h1[t] = st->h1_raw[t] * inv_s1;
            }
        } else {
            st->mode   = 2;
            st->cutoff = (final_sr < src_sample_rate) ? ((double)final_sr / (double)src_sample_rate) : 1.0;
            int rad    = (final_sr < src_sample_rate) ? (int)ceil(8.0 / st->cutoff) : 8;
            st->max_r  = (rad > 32) ? 32 : rad;
        }
    }

    st->chunk_buf = (int16_t *)malloc(chunk_samples * sizeof(int16_t));
    if (!st->chunk_buf) { free(st); return NULL; }
    return st;
}

int q4_aud_inc_streamer_push(q4_aud_inc_streamer_t *st,
                             const float *pcm_f32,
                             size_t n_samples,
                             bool is_final) {
    if (!st) return Q4_AUD_ERR_ARG;
    if (st->cancelled || st->finished) return Q4_AUD_OK;

    if (pcm_f32 && n_samples > 0u) {
        if (st->in_len + n_samples > st->in_cap) {
            size_t ncap = (st->in_cap > 0u) ? (st->in_cap * 2u) : 8192u;
            while (ncap < st->in_len + n_samples) ncap *= 2u;
            float *nb = (float *)realloc(st->in_buf, ncap * sizeof(float));
            if (!nb) return Q4_AUD_ERR_OOM;
            st->in_buf = nb;
            st->in_cap = ncap;
        }
        memcpy(st->in_buf + st->in_len, pcm_f32, n_samples * sizeof(float));
        st->in_len += n_samples;
    }

    const size_t total_in = st->in_base_idx + st->in_len;
    size_t total_out_final = 0u;
    if (is_final) {
        st->finished = true;
        if (total_in == 0u) return Q4_AUD_OK;
        if (st->mode == 0) {
            total_out_final = total_in;
        } else {
            total_out_final = (size_t)llround((double)total_in / st->ratio);
            if (total_out_final == 0u) total_out_final = 1u;
        }
    }

    while (!st->cancelled) {
        size_t want = st->chunk_samples;
        bool chunk_final = false;
        if (is_final) {
            if (st->emitted >= total_out_final) break;
            const size_t rem = total_out_final - st->emitted;
            if (rem <= st->chunk_samples) {
                want = rem;
                chunk_final = true;
            }
        } else {
            const size_t last_i = st->emitted + st->chunk_samples - 1u;
            size_t need_in = 0u;
            if (st->mode == 0) {
                need_in = last_i + 1u;
            } else if (st->mode == 1) {
                const size_t last_ic = (last_i >> 1) * 3u + ((last_i & 1u) ? 1u : 0u);
                need_in = last_ic + 13u;
            } else {
                const size_t last_ic = (size_t)floor((double)last_i * st->ratio);
                need_in = last_ic + (size_t)st->max_r + 1u;
            }
            if (total_in < need_in) break;
        }

        if (st->mode == 0) {
            for (size_t j = 0u; j < want; j++) {
                const size_t gidx = st->emitted + j;
                const float v = (gidx >= st->in_base_idx && gidx < total_in)
                              ? st->in_buf[gidx - st->in_base_idx]
                              : 0.0f;
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(v);
            }
        } else if (st->mode == 1) {
            enum { kR = 12, kTaps = 25 };
            for (size_t j = 0u; j < want; j++) {
                const size_t    i    = st->emitted + j;
                const size_t    pair = i >> 1;
                const bool      odd  = ((i & 1u) != 0u);
                const ptrdiff_t ic   = (ptrdiff_t)(pair * 3u + (odd ? 1u : 0u));
                float out_v = 0.0f;
                if (ic >= (ptrdiff_t)kR && (size_t)(ic + kR) < total_in &&
                    (size_t)(ic - kR) >= st->in_base_idx) {
                    const float *h   = odd ? st->h1 : st->h0;
                    const float *src = st->in_buf + ((size_t)(ic - kR) - st->in_base_idx);
                    float acc = 0.0f;
                    for (int t = 0; t < kTaps; t++) acc += src[t] * h[t];
                    out_v = acc;
                } else {
                    const float *h = odd ? st->h1_raw : st->h0_raw;
                    double acc = 0.0, wsum = 0.0;
                    for (int r = -kR; r <= kR; r++) {
                        const ptrdiff_t k = ic + r;
                        if (k < 0 || (size_t)k >= total_in || (size_t)k < st->in_base_idx) continue;
                        const double w = (double)h[r + kR];
                        acc  += (double)st->in_buf[(size_t)k - st->in_base_idx] * w;
                        wsum += w;
                    }
                    out_v = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
                }
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(out_v);
            }
        } else {
            for (size_t j = 0u; j < want; j++) {
                const size_t i      = st->emitted + j;
                const double center = (double)i * st->ratio;
                const int    ic     = (int)floor(center);
                double acc = 0.0, wsum = 0.0;
                for (int k = ic - st->max_r; k <= ic + st->max_r; k++) {
                    if (k < 0 || (size_t)k >= total_in || (size_t)k < st->in_base_idx) continue;
                    const double d   = (double)k - center;
                    const double x   = d * st->cutoff;
                    const double s   = (fabs(x) < 1e-12) ? 1.0 : (sin(M_PI * x) / (M_PI * x));
                    const double u   = d / (double)(st->max_r + 1);
                    const double win = (fabs(u) < 1.0) ? (0.5 * (1.0 + cos(M_PI * u))) : 0.0;
                    const double w   = s * win;
                    acc  += (double)st->in_buf[(size_t)k - st->in_base_idx] * w;
                    wsum += w;
                }
                const float out_v = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
                st->chunk_buf[j] = aud_f32_to_pcm16_sample(out_v);
            }
        }

        st->emitted += want;
        if (!st->cb(st->chunk_buf, want, st->final_sr, chunk_final, st->user)) {
            st->cancelled = true;
            break;
        }
    }

    /* Compact sliding input buffer to keep RAM strictly O(1) across long utterances */
    if (!st->cancelled && !is_final && st->in_len > 0u) {
        size_t keep_from;
        if (st->mode == 0) {
            keep_from = st->emitted;
        } else if (st->mode == 1) {
            const size_t next_ic = (st->emitted >> 1) * 3u + ((st->emitted & 1u) ? 1u : 0u);
            keep_from = (next_ic > 12u) ? (next_ic - 12u) : 0u;
        } else {
            const size_t next_ic = (size_t)floor((double)st->emitted * st->ratio);
            keep_from = (next_ic > (size_t)st->max_r) ? (next_ic - (size_t)st->max_r) : 0u;
        }
        if (keep_from > st->in_base_idx) {
            size_t drop = keep_from - st->in_base_idx;
            if (drop > st->in_len) drop = st->in_len;
            const size_t rem = st->in_len - drop;
            if (rem > 0u) memmove(st->in_buf, st->in_buf + drop, rem * sizeof(float));
            st->in_len       = rem;
            st->in_base_idx += drop;
        }
    }
    return Q4_AUD_OK;
}

void q4_aud_inc_streamer_stats(const q4_aud_inc_streamer_t *st,
                               size_t *out_emitted_samples,
                               uint32_t *out_final_sr,
                               bool *out_cancelled) {
    if (!st) return;
    if (out_emitted_samples) *out_emitted_samples = st->emitted;
    if (out_final_sr)        *out_final_sr        = st->final_sr;
    if (out_cancelled)       *out_cancelled       = st->cancelled;
}

void q4_aud_inc_streamer_destroy(q4_aud_inc_streamer_t *st) {
    if (!st) return;
    free(st->chunk_buf);
    free(st->in_buf);
    free(st);
}

/* =========================================================================
 * 4. Slaney Mel Filterbank, 128-bin Whisper/Qwen3 & 100-bin Vocos Log-Mel
 * ========================================================================= */

static double hz_to_mel_slaney(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep     = log(6.4) / 27.0;
    if (hz >= min_log_hz) return min_log_mel + log(hz / min_log_hz) / logstep;
    return hz / f_sp;
}

static double mel_to_hz_slaney(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep     = log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * exp(logstep * (mel - min_log_mel));
    return mel * f_sp;
}

static double hz_to_mel_htk(double hz) {
    return 2595.0 * log10(1.0 + hz / 700.0);
}

static double mel_to_hz_htk(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

static float *build_mel_filterbank(uint32_t sample_rate,
                                   uint32_t n_fft,
                                   uint32_t n_mels,
                                   double f_min,
                                   double f_max,
                                   bool slaney_scale,
                                   bool slaney_norm) {
    if (sample_rate == 0u || n_fft < 2u || n_mels == 0u || n_mels > 4096u || !(f_max > f_min)) return NULL;
    const uint32_t n_bins = n_fft / 2u + 1u;
    float *fb = (float *)calloc((size_t)n_mels * n_bins, sizeof(float));
    double *pts = (double *)calloc((size_t)n_mels + 2u, sizeof(double));
    if (!fb || !pts) { free(fb); free(pts); return NULL; }

    const double mel_min = slaney_scale ? hz_to_mel_slaney(f_min) : hz_to_mel_htk(f_min);
    const double mel_max = slaney_scale ? hz_to_mel_slaney(f_max) : hz_to_mel_htk(f_max);
    for (uint32_t i = 0u; i < n_mels + 2u; i++) {
        const double m = mel_min + (mel_max - mel_min) * (double)i / (double)(n_mels + 1u);
        pts[i] = slaney_scale ? mel_to_hz_slaney(m) : mel_to_hz_htk(m);
    }

    for (uint32_t m = 0u; m < n_mels; m++) {
        const double f_left   = pts[m];
        const double f_center = pts[m + 1u];
        const double f_right  = pts[m + 2u];
        if (!(f_right > f_left)) continue;
        const double enorm = slaney_norm ? (2.0 / (f_right - f_left)) : 1.0;
        for (uint32_t k = 0u; k < n_bins; k++) {
            const double fk = (double)k * (double)sample_rate / (double)n_fft;
            double w = 0.0;
            if (fk >= f_left && fk <= f_center && f_center > f_left) {
                w = (fk - f_left) / (f_center - f_left);
            } else if (fk > f_center && fk <= f_right && f_right > f_center) {
                w = (f_right - fk) / (f_right - f_center);
            }
            fb[(size_t)m * n_bins + k] = (float)(w * enorm);
        }
    }
    free(pts);
    return fb;
}

int q4_aud_mel_whisper_128(const float *pcm_16k,
                           size_t n_samples,
                           uint32_t sample_rate,
                           uint32_t n_fft,
                           uint32_t hop_length,
                           uint32_t n_mel_bins,
                           float **out_mel,
                           uint32_t *out_n_frames) {
    if (!pcm_16k || n_samples == 0u || sample_rate == 0u || n_mel_bins == 0u ||
        !out_mel || !out_n_frames) {
        return Q4_AUD_ERR_ARG;
    }
    *out_mel = NULL;
    *out_n_frames = 0u;

    float *re = NULL, *im = NULL;
    uint32_t n_frames = 0u;
    int rc = q4_aud_stft(pcm_16k, n_samples, n_fft, hop_length, true, &re, &im, &n_frames);
    if (rc != Q4_AUD_OK) return rc;
    /* Whisper/Qwen3 drops the trailing redundant frame when n_frames > 1 */
    if (n_frames > 1u) n_frames -= 1u;

    const uint32_t n_bins = n_fft / 2u + 1u;
    float *fb  = build_mel_filterbank(sample_rate, n_fft, n_mel_bins,
                                      0.0, (double)sample_rate * 0.5, true, true);
    float *mel = (float *)malloc((size_t)n_mel_bins * n_frames * sizeof(float));
    if (!fb || !mel) {
        free(re); free(im); free(fb); free(mel);
        return Q4_AUD_ERR_OOM;
    }

    float max_log = -1e30f;
    for (uint32_t m = 0u; m < n_mel_bins; m++) {
        const float *fb_m = fb + (size_t)m * n_bins;
        uint32_t k_lo = 0u, k_hi = n_bins;
        while (k_lo < n_bins && fb_m[k_lo] == 0.0f) k_lo++;
        while (k_hi > k_lo && fb_m[k_hi - 1u] == 0.0f) k_hi--;
        float *dst_m = mel + (size_t)m * n_frames;
        for (uint32_t t = 0u; t < n_frames; t++) {
            const float *rt = re + (size_t)t * n_bins;
            const float *it = im + (size_t)t * n_bins;
            double acc = 0.0;
            for (uint32_t k = k_lo; k < k_hi; k++) {
                const double pwr = (double)rt[k] * (double)rt[k] + (double)it[k] * (double)it[k];
                acc += (double)fb_m[k] * pwr;
            }
            if (acc < 1e-10) acc = 1e-10;
            const float lv = (float)log10(acc);
            dst_m[t] = lv;
            if (lv > max_log) max_log = lv;
        }
    }

    const float floor_v = max_log - 8.0f;
    const size_t total = (size_t)n_mel_bins * n_frames;
    for (size_t i = 0u; i < total; i++) {
        float v = mel[i];
        if (v < floor_v) v = floor_v;
        mel[i] = (v + 4.0f) * 0.25f;
    }

    free(re); free(im); free(fb);
    *out_mel      = mel;
    *out_n_frames = n_frames;
    return Q4_AUD_OK;
}

int q4_aud_mel_cohere_128(const float *pcm_16k,
                          size_t n_samples,
                          uint32_t sample_rate,
                          uint32_t n_fft,
                          uint32_t win_length,
                          uint32_t hop_length,
                          uint32_t n_mel_bins,
                          float preemphasis,
                          const float *fb_opt,
                          const float *window_opt,
                          float **out_mel_tm,
                          uint32_t *out_n_frames) {
    if (!pcm_16k || n_samples == 0u || sample_rate == 0u ||
        n_fft < 16u || (n_fft & 1u) != 0u || hop_length == 0u ||
        n_mel_bins == 0u || !out_mel_tm || !out_n_frames) {
        return Q4_AUD_ERR_ARG;
    }
    if (win_length == 0u || win_length > n_fft) win_length = n_fft;
    *out_mel_tm   = NULL;
    *out_n_frames = 0u;

    /* 1. Pre-emphasis: y[0] = x[0], y[t] = x[t] - preemphasis * x[t-1] */
    float *pe = (float *)malloc(n_samples * sizeof(float));
    if (!pe) return Q4_AUD_ERR_OOM;
    pe[0] = pcm_16k[0];
    if (preemphasis > 0.0f) {
        for (size_t i = 1u; i < n_samples; i++) {
            pe[i] = pcm_16k[i] - preemphasis * pcm_16k[i - 1u];
        }
    } else {
        memcpy(pe, pcm_16k, n_samples * sizeof(float));
    }

    /* 2. Centered window of length win_length zero-padded symmetrically into n_fft */
    float *win_full = (float *)calloc(n_fft, sizeof(float));
    float *re       = (float *)malloc(n_fft * sizeof(float));
    float *im       = (float *)malloc(n_fft * sizeof(float));
    if (!win_full || !re || !im) {
        free(pe); free(win_full); free(re); free(im);
        return Q4_AUD_ERR_OOM;
    }
    const uint32_t wpad = (n_fft - win_length) / 2u;
    if (window_opt) {
        memcpy(win_full + wpad, window_opt, (size_t)win_length * sizeof(float));
    } else {
        /* Symmetric (periodic=False) Hann window matching CohereAsrFeatureExtractor */
        const double denom = (win_length > 1u) ? (double)(win_length - 1u) : 1.0;
        for (uint32_t i = 0u; i < win_length; i++) {
            win_full[wpad + i] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)i / denom)));
        }
    }

    /* 3. Mel filterbank [n_mel_bins, n_fft/2 + 1] (baked fb_opt or Slaney fallback) */
    const uint32_t n_bins = n_fft / 2u + 1u;
    float *fb_owned = NULL;
    const float *fb = fb_opt;
    if (!fb) {
        fb_owned = build_mel_filterbank(sample_rate, n_fft, n_mel_bins,
                                        0.0, (double)sample_rate * 0.5, true, true);
        if (!fb_owned) {
            free(pe); free(win_full); free(re); free(im);
            return Q4_AUD_ERR_OOM;
        }
        fb = fb_owned;
    }

    /* Valid frame count matches CohereAsrFeatureExtractor features_lengths = n_samples / hop_length */
    uint32_t n_frames = (uint32_t)(n_samples / hop_length);
    if (n_frames == 0u) n_frames = 1u;

    float *mel = (float *)malloc((size_t)n_frames * n_mel_bins * sizeof(float));
    float *pwr = (float *)malloc((size_t)n_bins * sizeof(float));
    uint32_t *k_lo = (uint32_t *)malloc((size_t)n_mel_bins * sizeof(uint32_t));
    uint32_t *k_hi = (uint32_t *)malloc((size_t)n_mel_bins * sizeof(uint32_t));
    aud_fft_plan_t plan;
    int rc_plan = (mel && pwr && k_lo && k_hi) ? aud_fft_plan_init(&plan, n_fft, false) : Q4_AUD_ERR_OOM;
    if (!mel || !pwr || !k_lo || !k_hi || rc_plan != Q4_AUD_OK) {
        free(pe); free(win_full); free(re); free(im); free(fb_owned);
        free(mel); free(pwr); free(k_lo); free(k_hi);
        return (rc_plan != Q4_AUD_OK) ? rc_plan : Q4_AUD_ERR_OOM;
    }

    /* Exact sparse non-zero filterbank spans [k_lo[m], k_hi[m]) (~15x fewer MACs, 0-ULP!) */
    for (uint32_t m = 0u; m < n_mel_bins; m++) {
        const float *fb_m = fb + (size_t)m * n_bins;
        uint32_t lo = 0u, hi = n_bins;
        while (lo < n_bins && fb_m[lo] == 0.0f) lo++;
        while (hi > lo && fb_m[hi - 1u] == 0.0f) hi--;
        k_lo[m] = lo;
        k_hi[m] = hi;
    }

    const int64_t half_fft = (int64_t)(n_fft / 2u);
    const double log_guard = 5.9604644775390625e-8; /* exact 2^-24 */
    int rc = Q4_AUD_OK;
    for (uint32_t t = 0u; t < n_frames; t++) {
        const int64_t start = (int64_t)t * (int64_t)hop_length - half_fft;
        for (uint32_t k = 0u; k < n_fft; k++) {
            const int64_t idx = start + (int64_t)k;
            const float s = (idx >= 0 && (size_t)idx < n_samples) ? pe[idx] : 0.0f;
            re[k] = s * win_full[k];
            im[k] = 0.0f;
        }
        rc = aud_fft_plan_exec(&plan, re, im);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t k = 0u; k < n_bins; k++) {
            pwr[k] = re[k] * re[k] + im[k] * im[k];
        }
        float *dst_t = mel + (size_t)t * n_mel_bins;
        for (uint32_t m = 0u; m < n_mel_bins; m++) {
            const float *fb_m = fb + (size_t)m * n_bins;
            const uint32_t lo = k_lo[m];
            const uint32_t hi = k_hi[m];
            double acc = 0.0;
            for (uint32_t k = lo; k < hi; k++) acc += (double)fb_m[k] * (double)pwr[k];
            dst_t[m] = (float)log(acc + log_guard);
        }
    }

    aud_fft_plan_free(&plan);
    free(pe); free(win_full); free(re); free(im); free(fb_owned); free(pwr); free(k_lo); free(k_hi);
    if (rc != Q4_AUD_OK) { free(mel); return rc; }

    /* 4. Per-feature zero-mean unit-variance normalization (eps = 1e-5, Bessel N-1 divisor) */
    const double eps = 1e-5;
    if (n_frames > 1u) {
        const double inv_t  = 1.0 / (double)n_frames;
        const double inv_t1 = 1.0 / (double)(n_frames - 1u);
        for (uint32_t m = 0u; m < n_mel_bins; m++) {
            double sum = 0.0;
            for (uint32_t t = 0u; t < n_frames; t++) sum += (double)mel[(size_t)t * n_mel_bins + m];
            const double mean = sum * inv_t;
            double vsum = 0.0;
            for (uint32_t t = 0u; t < n_frames; t++) {
                const double d = (double)mel[(size_t)t * n_mel_bins + m] - mean;
                vsum += d * d;
            }
            const double inv_std = 1.0 / (sqrt(vsum * inv_t1) + eps);
            for (uint32_t t = 0u; t < n_frames; t++) {
                const size_t idx = (size_t)t * n_mel_bins + m;
                mel[idx] = (float)(((double)mel[idx] - mean) * inv_std);
            }
        }
    } else {
        memset(mel, 0, (size_t)n_mel_bins * sizeof(float));
    }

    *out_mel_tm   = mel;
    *out_n_frames = n_frames;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 4b. Incremental Streaming Cohere 128-bin Log-Mel Front-End
 *     (0-ULP bit-identical to q4_aud_mel_cohere_128 across arbitrary feeds)
 * ========================================================================= */

struct q4_aud_mel_cohere_stream_s {
    uint32_t       sample_rate;
    uint32_t       n_fft;
    uint32_t       win_length;
    uint32_t       hop_length;
    uint32_t       n_mel_bins;
    uint32_t       n_bins;
    float          preemphasis;
    float         *win_full;
    float         *fb;
    uint32_t      *k_lo;
    uint32_t      *k_hi;
    float         *re;
    float         *im;
    float         *pwr;
    aud_fft_plan_t plan;
    bool           plan_ok;

    /* Continuous pre-emphasis + compact sliding pe buffer */
    float          prev_x;
    bool           has_prev_x;
    float         *pe_buf;
    size_t         pe_len;
    size_t         pe_cap;
    size_t         pe_base_idx;
    size_t         total_samples;

    /* Raw unnormalized log-Mel frames [n_frames, n_mel_bins] */
    float         *raw_mel;
    uint32_t       n_frames;
    uint32_t       cap_frames;
    bool           finished;
};

static int cohere_mel_stream_compute_frame(q4_aud_mel_cohere_stream_t *ms, uint32_t t) {
    if (t >= ms->cap_frames) {
        uint32_t ncap = (ms->cap_frames > 0u) ? (ms->cap_frames * 2u) : 256u;
        while (ncap <= t) {
            if (ncap > UINT32_MAX / 2u) return Q4_AUD_ERR_OOM;
            ncap *= 2u;
        }
        float *nb = (float *)realloc(ms->raw_mel, (size_t)ncap * ms->n_mel_bins * sizeof(float));
        if (!nb) return Q4_AUD_ERR_OOM;
        ms->raw_mel    = nb;
        ms->cap_frames = ncap;
    }

    const int64_t half_fft = (int64_t)(ms->n_fft / 2u);
    const int64_t start    = (int64_t)t * (int64_t)ms->hop_length - half_fft;
    for (uint32_t k = 0u; k < ms->n_fft; k++) {
        const int64_t idx = start + (int64_t)k;
        float s = 0.0f;
        if (idx >= (int64_t)ms->pe_base_idx && idx < (int64_t)ms->total_samples) {
            const size_t rel = (size_t)(idx - (int64_t)ms->pe_base_idx);
            if (rel < ms->pe_len) s = ms->pe_buf[rel];
        }
        ms->re[k] = s * ms->win_full[k];
        ms->im[k] = 0.0f;
    }

    int rc = aud_fft_plan_exec(&ms->plan, ms->re, ms->im);
    if (rc != Q4_AUD_OK) return rc;

    for (uint32_t k = 0u; k < ms->n_bins; k++) {
        ms->pwr[k] = ms->re[k] * ms->re[k] + ms->im[k] * ms->im[k];
    }

    const double log_guard = 5.9604644775390625e-8; /* exact 2^-24 */
    float *dst_t = ms->raw_mel + (size_t)t * ms->n_mel_bins;
    for (uint32_t m = 0u; m < ms->n_mel_bins; m++) {
        const float *fb_m = ms->fb + (size_t)m * ms->n_bins;
        const uint32_t lo = ms->k_lo[m];
        const uint32_t hi = ms->k_hi[m];
        double acc = 0.0;
        for (uint32_t k = lo; k < hi; k++) acc += (double)fb_m[k] * (double)ms->pwr[k];
        dst_t[m] = (float)log(acc + log_guard);
    }
    ms->n_frames = t + 1u;
    return Q4_AUD_OK;
}

q4_aud_mel_cohere_stream_t *q4_aud_mel_cohere_stream_create(uint32_t sample_rate,
                                                            uint32_t n_fft,
                                                            uint32_t win_length,
                                                            uint32_t hop_length,
                                                            uint32_t n_mel_bins,
                                                            float preemphasis,
                                                            const float *fb_opt,
                                                            const float *window_opt) {
    if (sample_rate == 0u || n_fft < 16u || (n_fft & 1u) != 0u ||
        hop_length == 0u || n_mel_bins == 0u || n_mel_bins > 4096u) {
        return NULL;
    }
    if (win_length == 0u || win_length > n_fft) win_length = n_fft;

    q4_aud_mel_cohere_stream_t *ms = (q4_aud_mel_cohere_stream_t *)calloc(1u, sizeof(*ms));
    if (!ms) return NULL;
    ms->sample_rate = sample_rate;
    ms->n_fft       = n_fft;
    ms->win_length  = win_length;
    ms->hop_length  = hop_length;
    ms->n_mel_bins  = n_mel_bins;
    ms->n_bins      = n_fft / 2u + 1u;
    ms->preemphasis = preemphasis;

    ms->win_full = (float *)calloc(n_fft, sizeof(float));
    ms->re       = (float *)malloc(n_fft * sizeof(float));
    ms->im       = (float *)malloc(n_fft * sizeof(float));
    ms->pwr      = (float *)malloc(ms->n_bins * sizeof(float));
    ms->k_lo     = (uint32_t *)malloc(n_mel_bins * sizeof(uint32_t));
    ms->k_hi     = (uint32_t *)malloc(n_mel_bins * sizeof(uint32_t));
    if (fb_opt) {
        ms->fb = (float *)malloc((size_t)n_mel_bins * ms->n_bins * sizeof(float));
        if (ms->fb) memcpy(ms->fb, fb_opt, (size_t)n_mel_bins * ms->n_bins * sizeof(float));
    } else {
        ms->fb = build_mel_filterbank(sample_rate, n_fft, n_mel_bins,
                                      0.0, (double)sample_rate * 0.5, true, true);
    }
    if (!ms->win_full || !ms->re || !ms->im || !ms->pwr || !ms->k_lo || !ms->k_hi || !ms->fb ||
        aud_fft_plan_init(&ms->plan, n_fft, false) != Q4_AUD_OK) {
        q4_aud_mel_cohere_stream_destroy(ms);
        return NULL;
    }
    ms->plan_ok = true;

    const uint32_t wpad = (n_fft - win_length) / 2u;
    if (window_opt) {
        memcpy(ms->win_full + wpad, window_opt, (size_t)win_length * sizeof(float));
    } else {
        const double denom = (win_length > 1u) ? (double)(win_length - 1u) : 1.0;
        for (uint32_t i = 0u; i < win_length; i++) {
            ms->win_full[wpad + i] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)i / denom)));
        }
    }

    for (uint32_t m = 0u; m < n_mel_bins; m++) {
        const float *fb_m = ms->fb + (size_t)m * ms->n_bins;
        uint32_t lo = 0u, hi = ms->n_bins;
        while (lo < ms->n_bins && fb_m[lo] == 0.0f) lo++;
        while (hi > lo && fb_m[hi - 1u] == 0.0f) hi--;
        ms->k_lo[m] = lo;
        ms->k_hi[m] = hi;
    }
    return ms;
}

int q4_aud_mel_cohere_stream_feed_f32(q4_aud_mel_cohere_stream_t *ms,
                                      const float *pcm_16k,
                                      size_t n_samples,
                                      uint32_t *out_total_frames) {
    if (!ms || ms->finished) return Q4_AUD_ERR_ARG;
    if (n_samples > 0u && !pcm_16k) return Q4_AUD_ERR_ARG;

    if (n_samples > 0u) {
        if (ms->pe_len + n_samples > ms->pe_cap) {
            size_t ncap = (ms->pe_cap > 0u) ? (ms->pe_cap * 2u) : 4096u;
            while (ncap < ms->pe_len + n_samples) ncap *= 2u;
            float *nb = (float *)realloc(ms->pe_buf, ncap * sizeof(float));
            if (!nb) return Q4_AUD_ERR_OOM;
            ms->pe_buf = nb;
            ms->pe_cap = ncap;
        }
        float *dst = ms->pe_buf + ms->pe_len;
        const float pe = ms->preemphasis;
        for (size_t i = 0u; i < n_samples; i++) {
            const float x = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
            if (!ms->has_prev_x) {
                dst[i]         = x;
                ms->prev_x     = x;
                ms->has_prev_x = true;
            } else {
                dst[i]     = (pe > 0.0f) ? (x - pe * ms->prev_x) : x;
                ms->prev_x = x;
            }
        }
        ms->pe_len        += n_samples;
        ms->total_samples += n_samples;
    }

    const size_t half_fft = (size_t)(ms->n_fft / 2u);
    while (ms->total_samples >= (size_t)ms->n_frames * ms->hop_length + half_fft) {
        int rc = cohere_mel_stream_compute_frame(ms, ms->n_frames);
        if (rc != Q4_AUD_OK) return rc;
    }

    /* Compact sliding pre-emphasized buffer once past half_fft lookback */
    const int64_t keep_from = (int64_t)ms->n_frames * (int64_t)ms->hop_length - (int64_t)half_fft;
    if (keep_from > (int64_t)ms->pe_base_idx + 4096) {
        size_t drop = (size_t)(keep_from - (int64_t)ms->pe_base_idx);
        if (drop > ms->pe_len) drop = ms->pe_len;
        const size_t rem = ms->pe_len - drop;
        if (rem > 0u) memmove(ms->pe_buf, ms->pe_buf + drop, rem * sizeof(float));
        ms->pe_len      = rem;
        ms->pe_base_idx += drop;
    }

    if (out_total_frames) *out_total_frames = ms->n_frames;
    return Q4_AUD_OK;
}

int q4_aud_mel_cohere_stream_finish(q4_aud_mel_cohere_stream_t *ms,
                                    uint32_t *out_total_frames) {
    if (!ms) return Q4_AUD_ERR_ARG;
    if (ms->finished) {
        if (out_total_frames) *out_total_frames = ms->n_frames;
        return Q4_AUD_OK;
    }
    ms->finished = true;
    if (ms->total_samples == 0u) {
        if (out_total_frames) *out_total_frames = 0u;
        return Q4_AUD_OK;
    }
    uint32_t target_frames = (uint32_t)(ms->total_samples / ms->hop_length);
    if (target_frames == 0u) target_frames = 1u;
    while (ms->n_frames < target_frames) {
        int rc = cohere_mel_stream_compute_frame(ms, ms->n_frames);
        if (rc != Q4_AUD_OK) return rc;
    }
    if (ms->n_frames > target_frames) ms->n_frames = target_frames;
    if (out_total_frames) *out_total_frames = ms->n_frames;
    return Q4_AUD_OK;
}

const float *q4_aud_mel_cohere_stream_raw_mel(const q4_aud_mel_cohere_stream_t *ms,
                                              uint32_t *out_n_frames,
                                              uint32_t *out_n_mels) {
    if (!ms) {
        if (out_n_frames) *out_n_frames = 0u;
        if (out_n_mels)   *out_n_mels   = 0u;
        return NULL;
    }
    if (out_n_frames) *out_n_frames = ms->n_frames;
    if (out_n_mels)   *out_n_mels   = ms->n_mel_bins;
    return ms->raw_mel;
}

int q4_aud_mel_cohere_stream_copy_norm_slice(const q4_aud_mel_cohere_stream_t *ms,
                                             uint32_t start_frame,
                                             uint32_t n_frames,
                                             float *out_norm_tm) {
    if (!ms || !out_norm_tm || n_frames == 0u) return Q4_AUD_ERR_ARG;
    if (start_frame > ms->n_frames || n_frames > ms->n_frames - start_frame) return Q4_AUD_ERR_ARG;

    const uint32_t T_all = ms->n_frames;
    const uint32_t M     = ms->n_mel_bins;
    if (T_all <= 1u) {
        memset(out_norm_tm, 0, (size_t)n_frames * M * sizeof(float));
        return Q4_AUD_OK;
    }

    const double eps    = 1e-5;
    const double inv_t  = 1.0 / (double)T_all;
    const double inv_t1 = 1.0 / (double)(T_all - 1u);
    for (uint32_t m = 0u; m < M; m++) {
        double sum = 0.0;
        for (uint32_t t = 0u; t < T_all; t++) sum += (double)ms->raw_mel[(size_t)t * M + m];
        const double mean = sum * inv_t;
        double vsum = 0.0;
        for (uint32_t t = 0u; t < T_all; t++) {
            const double d = (double)ms->raw_mel[(size_t)t * M + m] - mean;
            vsum += d * d;
        }
        const double inv_std = 1.0 / (sqrt(vsum * inv_t1) + eps);
        for (uint32_t dt = 0u; dt < n_frames; dt++) {
            const float raw_v = ms->raw_mel[(size_t)(start_frame + dt) * M + m];
            out_norm_tm[(size_t)dt * M + m] = (float)(((double)raw_v - mean) * inv_std);
        }
    }
    return Q4_AUD_OK;
}

void q4_aud_mel_cohere_stream_destroy(q4_aud_mel_cohere_stream_t *ms) {
    if (!ms) return;
    if (ms->plan_ok) aud_fft_plan_free(&ms->plan);
    free(ms->win_full);
    free(ms->fb);
    free(ms->k_lo);
    free(ms->k_hi);
    free(ms->re);
    free(ms->im);
    free(ms->pwr);
    free(ms->pe_buf);
    free(ms->raw_mel);
    free(ms);
}

int q4_aud_mel_vocos_100(const float *pcm_24k,
                         size_t n_samples,
                         uint32_t sample_rate,
                         uint32_t n_fft,
                         uint32_t hop_length,
                         uint32_t n_mel_bins,
                         float **out_mel,
                         uint32_t *out_n_frames) {
    if (!pcm_24k || n_samples == 0u || sample_rate == 0u || n_mel_bins == 0u ||
        !out_mel || !out_n_frames) {
        return Q4_AUD_ERR_ARG;
    }
    *out_mel = NULL;
    *out_n_frames = 0u;

    float *re = NULL, *im = NULL;
    uint32_t n_frames = 0u;
    int rc = q4_aud_stft(pcm_24k, n_samples, n_fft, hop_length, true, &re, &im, &n_frames);
    if (rc != Q4_AUD_OK) return rc;

    const uint32_t n_bins = n_fft / 2u + 1u;
    /* Vocos 24 kHz uses HTK Mel filterbank (f_min=0, f_max=sr/2), power=1 magnitude + natural log */
    float *fb  = build_mel_filterbank(sample_rate, n_fft, n_mel_bins,
                                      0.0, (double)sample_rate * 0.5, false, false);
    float *mel = (float *)malloc((size_t)n_mel_bins * n_frames * sizeof(float));
    if (!fb || !mel) {
        free(re); free(im); free(fb); free(mel);
        return Q4_AUD_ERR_OOM;
    }

    for (uint32_t m = 0u; m < n_mel_bins; m++) {
        const float *fb_m = fb + (size_t)m * n_bins;
        uint32_t k_lo = 0u, k_hi = n_bins;
        while (k_lo < n_bins && fb_m[k_lo] == 0.0f) k_lo++;
        while (k_hi > k_lo && fb_m[k_hi - 1u] == 0.0f) k_hi--;
        float *dst_m = mel + (size_t)m * n_frames;
        for (uint32_t t = 0u; t < n_frames; t++) {
            const float *rt = re + (size_t)t * n_bins;
            const float *it = im + (size_t)t * n_bins;
            double acc = 0.0;
            for (uint32_t k = k_lo; k < k_hi; k++) {
                const double mag = sqrt((double)rt[k] * (double)rt[k] + (double)it[k] * (double)it[k] + 1e-12);
                acc += (double)fb_m[k] * mag;
            }
            if (acc < 1e-7) acc = 1e-7;
            dst_m[t] = (float)log(acc);
        }
    }

    free(re); free(im); free(fb);
    *out_mel      = mel;
    *out_n_frames = n_frames;
    return Q4_AUD_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
