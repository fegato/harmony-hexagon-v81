/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * d05_prefetch.c - Engine v1.3.0 Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch Predictor
 *
 * Implements:
 *   1. Host ARM64 FP16 40-layer x 16-row ErrorHistoryRing (~2.82 MiB heap, 0 B CDSP VA,
 *      allocated lazily ONLY when --prefetch-d05 != off).
 *   2. <200 ns pre-SGEMM short-circuit (ring full && top candidate margin < -2.5).
 *   3. ARM64 NEON FP16->FP32 kernel-smoothed error correction (<15 us on Oryon):
 *        cos_mat[K, N_h] = xh @ past_h^T
 *        sim[K, N_h]     = softmax(8.0 * cos_mat)
 *        corrected[K,256]= early + sim @ past_e
 *   4. Exact 17-feature vector + embedded StandardScaler-folded 305-param (1.22 KiB)
 *      17->16(ReLU)->1 FP32 MLP calibrated on real Qwen4-35B-A3B traces for K1/K4/K8.
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_D05_USE_NEON 1
#else
#define Q4_D05_USE_NEON 0
#endif

/* Exact byte-offset ABI locks synced with dsp/q4_dsp_internal.h (INC_DIFF=0) */
_Static_assert(offsetof(q4_d05_mailbox_t, pf_seq)              == 0u,     "d05 pf_seq offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_seq)          == 8u,     "d05 actual_seq offset");
_Static_assert(offsetof(q4_d05_mailbox_t, target_layer)        == 16u,    "d05 target_layer offset");
_Static_assert(offsetof(q4_d05_mailbox_t, batch_k)             == 20u,    "d05 batch_k offset");
_Static_assert(offsetof(q4_d05_mailbox_t, flags)               == 24u,    "d05 flags offset");
_Static_assert(offsetof(q4_d05_mailbox_t, n_cands)             == 28u,    "d05 n_cands offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_layer)        == 32u,    "d05 actual_layer offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_batch_k)      == 36u,    "d05 actual_batch_k offset");
_Static_assert(offsetof(q4_d05_mailbox_t, cands)               == 40u,    "d05 cands offset");
_Static_assert(offsetof(q4_d05_mailbox_t, dsp_auto_skips)      == 88u,    "d05 dsp_auto_skips offset");
_Static_assert(offsetof(q4_d05_mailbox_t, dsp_short_circuits)  == 92u,    "d05 dsp_short_circuits offset");
_Static_assert(offsetof(q4_d05_mailbox_t, pf_ack_seq)          == 128u,   "d05 pf_ack_seq offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_ack_seq)      == 136u,   "d05 actual_ack_seq offset");
_Static_assert(offsetof(q4_d05_mailbox_t, host_ring_full_mask) == 144u,   "d05 host_ring_full_mask offset");
_Static_assert(offsetof(q4_d05_mailbox_t, early_logits_f16)    == 256u,   "d05 early_logits_f16 offset");
_Static_assert(offsetof(q4_d05_mailbox_t, x_norm_f16)          == 4352u,  "d05 x_norm_f16 offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_logits_f16)   == 37120u, "d05 actual_logits_f16 offset");

#define D05_DIM      2048u
#define D05_EXPERTS  256u
#define D05_MAX_LAY  40u
#define D05_CAP_OUT  6u

typedef struct q4_d05_mlp_weights {
    float logit_thr;
    float w1[Q4_D05_MLP_HID][Q4_D05_NUM_FEATS];
    float b1[Q4_D05_MLP_HID];
    float w2[Q4_D05_MLP_HID];
    float b2;
} q4_d05_mlp_weights_t;

static const q4_d05_mlp_weights_t k_d05_mlp_k1 = {
    0.537913f,
    {
        { -3.245719f, -5.103241f, -4.33258f, 0.103677f, -0.240698f, 0.176811f, -8.338946f, 1.587274f, 1.356273f, 0.216115f, 12.441817f, -0.225435f, -5.427215f, 2.542457f, 6.078402f, -0.083687f, -2.369955f },
        { -3.556566f, -2.521894f, -3.246025f, -1.350108f, -1.00216f, -1.02801f, 1.143922f, 0.255705f, 4.110874f, 0.119749f, -3.020339f, 1.576827f, -3.931346f, -5.298204f, 2.524357f, -1.654763f, -1.919998f },
        { 2.203108f, 3.114339f, 2.606246f, 0.280244f, -1.155435f, -0.784605f, 6.093992f, 0.348382f, 0.984191f, -0.041248f, 11.738424f, -0.570394f, -2.945517f, 3.211877f, 12.8448f, 4.413396f, -1.346757f },
        { -0.20785f, 0.165407f, -0.801759f, 2.222815f, -0.68779f, -1.953281f, 30.06951f, 2.676749f, 0.528509f, -0.170988f, -3.548465f, -2.625624f, 2.492376f, 0.494767f, -0.42882f, -1.098147f, -0.15675f },
        { 2.008636f, 2.338142f, 2.578908f, 0.130933f, -0.337192f, -0.824269f, -10.584051f, -0.454187f, 0.683224f, -0.054158f, -16.345942f, 2.002463f, 3.233138f, 0.408039f, -2.686817f, 2.14234f, 2.388454f },
        { 3.887766f, 3.705654f, 3.389333f, 0.420955f, -1.26065f, -0.576086f, -1.34524f, 0.779324f, 1.172808f, 0.222566f, -8.156655f, 1.024423f, -3.275969f, -0.383472f, -1.390633f, 1.628591f, -1.034527f },
        { -1.719811f, -2.502738f, -2.650915f, -1.72539f, 0.540101f, -1.265205f, 18.959625f, -3.074502f, 0.792788f, -0.139133f, -11.5381f, 1.656928f, 9.535098f, 1.538597f, -5.532405f, -3.632269f, -3.199808f },
        { 0.531685f, 0.107605f, -0.127225f, -0.870492f, 0.530003f, -0.013431f, 11.162417f, 1.827172f, -0.526744f, -0.21711f, -2.441254f, 4.783414f, -10.602689f, -9.010133f, -4.992023f, -2.479061f, -0.650164f },
        { -1.089378f, -0.514239f, -0.293401f, 1.473583f, -0.609176f, -1.450142f, 19.574594f, 1.041243f, 2.843652f, 0.08067f, 19.04069f, -2.597273f, 2.480758f, 3.17052f, -6.093021f, -2.593757f, -4.359441f },
        { -3.170247f, -2.083566f, -2.182924f, -0.131502f, 1.703849f, -1.58056f, -13.423194f, 1.226129f, 0.490047f, -0.109595f, 6.060378f, 4.408847f, 0.901263f, 3.740694f, -1.034795f, -2.819653f, -3.311191f },
        { -4.100095f, -3.176773f, -3.297518f, 0.642831f, 3.203895f, -0.198374f, -17.550951f, -0.384644f, -0.311308f, 0.03023f, -2.677994f, 1.187669f, 1.928638f, -1.031225f, -0.931942f, -2.895873f, 0.123896f },
        { -0.887172f, -0.362576f, -1.443034f, -5.451702f, -3.690066f, 0.40327f, -19.16409f, 0.197498f, 3.442254f, 0.09575f, 4.559936f, 4.58076f, 0.831808f, 7.495175f, -5.450073f, -4.885413f, -2.843563f },
        { -1.183602f, -2.029164f, -1.566571f, -6.32294f, -2.774615f, -1.344831f, 18.763626f, 0.574649f, -3.088854f, -0.171987f, -2.414652f, -0.351269f, -1.409174f, -2.189196f, 2.1323f, -0.437212f, -0.052677f },
        { 1.844127f, 1.24195f, 1.174947f, -0.300887f, -0.404501f, -0.03406f, -4.426857f, -1.011559f, 0.108036f, -0.209293f, -5.101695f, -0.528242f, 1.524028f, 0.754569f, 2.037919f, 3.427846f, -0.022104f },
        { -2.038048f, -2.511789f, -2.071581f, -5.127831f, -1.798226f, 0.475655f, 16.821611f, -3.018168f, -5.728094f, 0.057301f, -4.407031f, 3.76696f, -1.232264f, 2.659252f, -3.015551f, -3.744178f, -0.534488f },
        { -0.118246f, -0.061589f, 0.014105f, -0.566784f, 2.746875f, -0.101687f, -0.526121f, -0.130688f, 0.363512f, 0.011372f, -3.563173f, 9.665146f, -8.969756f, 2.389258f, -5.437546f, -4.122983f, -0.407521f },
    },
    { -19.680901f, -9.133287f, 0.643052f, -7.599892f, 7.118186f, 9.228816f, -11.178003f, -0.770531f, -15.813825f, -21.625622f, -8.919329f, -9.67923f, -4.52231f, 6.449543f, -5.872826f, -11.363944f },
    { 0.457693f, -0.684221f, 0.393549f, 0.319035f, 0.250223f, 0.18888f, 0.571654f, 0.44823f, -0.342112f, -0.268356f, -0.58543f, -0.678938f, -0.440825f, 0.033652f, -0.413139f, -0.621721f },
    -0.892596f
};

static const q4_d05_mlp_weights_t k_d05_mlp_k4 = {
    0.59739f,
    {
        { 0.748796f, 0.434852f, -1.764648f, -0.44915f, 0.804132f, 0.229343f, -4.632721f, 0.283964f, -1.676497f, 0.216115f, 5.424118f, 1.279974f, -2.467763f, -2.187059f, -3.385388f, -1.519909f, 2.096476f },
        { -5.085369f, -0.420718f, 4.358501f, -0.57748f, 0.056412f, 0.959691f, -15.717591f, 2.235109f, 1.803085f, 0.119749f, -10.822364f, -0.639963f, -0.667619f, 0.884326f, 0.766272f, -2.361644f, -0.496756f },
        { 2.052192f, -0.000411f, -0.958508f, -0.051515f, 0.074145f, 0.160681f, 6.765919f, -5.969567f, -1.613043f, -0.041248f, 0.634341f, -0.185099f, 0.295204f, 0.063691f, 4.165609f, 2.336507f, -0.036792f },
        { 2.79843f, 1.933849f, -1.710965f, 0.954997f, -0.043912f, 0.089787f, -1.141325f, 0.292356f, 0.256897f, -0.170988f, -11.193597f, 0.63282f, 8.144133f, -2.276345f, 0.728421f, 1.413741f, -0.400655f },
        { 1.29762f, 0.10637f, 1.776008f, -0.414635f, 0.424441f, -1.591024f, 31.783621f, 1.396361f, 1.10072f, -0.054158f, -0.772047f, -1.979847f, 1.558235f, 3.052647f, 4.689264f, 2.539569f, -0.119748f },
        { -0.089124f, 2.207729f, 3.805591f, 0.370253f, 0.239822f, -0.341556f, -14.140791f, -0.123081f, 1.957446f, 0.222566f, -7.73307f, 3.255348f, 5.638603f, 0.378932f, 2.645017f, -0.779239f, -0.345203f },
        { 4.545247f, -1.539862f, 2.1635f, -0.203843f, -0.839625f, -0.857109f, -0.302857f, -0.897296f, 0.777842f, -0.139133f, 7.121836f, 3.230627f, 3.387013f, -0.024832f, -2.871382f, 1.891763f, 0.209922f },
        { 1.058255f, -1.237298f, 0.038524f, 1.104338f, -1.150231f, -0.357076f, 0.323804f, 1.780719f, 0.330743f, -0.21711f, 0.700939f, 3.118237f, -3.26839f, -4.659018f, 1.837262f, 0.865654f, -0.133566f },
        { 2.916561f, -0.31154f, 2.0387f, 0.08486f, -0.190251f, -1.515739f, 19.241065f, 0.8005f, 1.021474f, 0.08067f, -0.242586f, 0.02377f, 2.975876f, -0.84449f, -1.437017f, 2.172917f, 1.268907f },
        { -4.148289f, -0.271888f, 2.218923f, -0.182665f, 0.507961f, -1.144259f, 20.892874f, 1.936281f, 0.049993f, -0.109595f, 7.621373f, 6.000664f, -0.548923f, 5.381652f, 0.34315f, -2.554191f, -0.662988f },
        { 4.334904f, 0.882361f, -0.676759f, -0.23155f, 0.040349f, -1.066891f, 5.064458f, -0.44116f, -0.041567f, 0.03023f, -1.033006f, 0.753246f, -1.524964f, 1.190615f, 8.674596f, 6.25879f, -0.598298f },
        { -2.526145f, 2.501357f, -1.955653f, 0.296567f, -0.487261f, -1.384697f, 3.773154f, -1.194847f, 2.817106f, 0.09575f, 4.364571f, -0.265507f, 0.492879f, 1.989372f, 0.970796f, -2.878451f, -2.583145f },
        { -7.362702f, -1.158789f, 2.842909f, -0.036565f, -0.428402f, -0.460852f, -7.445138f, -2.116319f, -0.371569f, -0.171987f, -3.940113f, 1.629942f, 2.552966f, -2.879175f, -0.602466f, -4.232501f, -0.315829f },
        { 4.874873f, 0.884633f, 1.135384f, -0.275533f, -0.118152f, 0.060224f, -5.267765f, -2.233203f, 0.19349f, -0.209293f, 2.593181f, -2.090834f, 0.213676f, 2.673857f, 10.448921f, 7.512272f, -0.642096f },
        { -4.399526f, -0.210077f, -1.203873f, -3.133798f, 0.606161f, -0.920752f, 27.484495f, 1.005791f, 0.392621f, 0.057301f, 1.056992f, -1.19606f, -0.150045f, -1.805886f, 1.655798f, -3.469248f, 0.329228f },
        { -4.842062f, -2.264468f, 3.510197f, -0.22888f, 0.027337f, 0.062834f, -1.051725f, -3.792166f, -0.573949f, 0.011372f, 3.35544f, 4.555066f, -3.864694f, 2.84963f, -2.627942f, -4.056415f, -0.533172f },
    },
    { -3.908065f, 8.364565f, 0.740799f, 6.693703f, -7.396174f, -2.244513f, -7.024865f, -1.217867f, -7.589824f, -16.924788f, -3.097103f, -7.253779f, 4.578998f, 4.73969f, -5.100478f, -4.852713f },
    { 0.222806f, -0.388474f, -1.185837f, 0.224094f, 0.22392f, 0.382469f, 0.253605f, 0.183461f, 0.328923f, -0.343726f, 0.226931f, -0.351983f, -0.5199f, 0.402472f, -0.315926f, -0.336013f },
    -0.961264f
};

static const q4_d05_mlp_weights_t k_d05_mlp_k8 = {
    0.586773f,
    {
        { 2.389491f, -1.214493f, -2.950698f, -0.3065f, 0.04229f, -0.213958f, -9.445799f, 0.032658f, -2.322929f, 0.216115f, 3.899658f, -0.016542f, -3.705868f, -3.780032f, -2.424076f, 0.509284f, -0.02665f },
        { -6.49277f, -1.959371f, 3.316555f, -0.472323f, -0.045145f, 0.290325f, -10.156306f, -0.918652f, 2.387146f, 0.119749f, -12.07572f, -0.170463f, -0.622646f, -0.249102f, 0.396351f, -3.596416f, -1.528688f },
        { 1.304196f, -0.349263f, -0.598658f, 0.152204f, -0.02653f, 0.054377f, 13.680222f, -6.133945f, -1.55631f, -0.041248f, 0.063519f, 0.17116f, 0.727731f, -0.289202f, 2.500157f, 1.14017f, 0.130936f },
        { -1.435294f, 1.249097f, -1.206191f, 0.304375f, 0.016962f, -0.201513f, 4.131957f, 0.862791f, 2.012667f, -0.170988f, -8.198867f, -0.077905f, -1.582858f, -3.435194f, 1.160592f, -1.87744f, -0.074507f },
        { 1.577929f, -0.022205f, 2.104272f, -0.302227f, -0.043321f, -0.50898f, 27.31638f, -1.381418f, 0.325227f, -0.054158f, -0.061866f, -0.179574f, -4.080247f, -0.46212f, 7.851534f, 4.366922f, 0.617483f },
        { 3.838641f, -0.124671f, 1.292432f, 0.493047f, -0.373234f, -1.327667f, 26.086832f, 0.790133f, 0.631354f, 0.222566f, 3.230841f, -0.354792f, 1.605368f, -1.439508f, 1.133971f, 1.913385f, 0.689088f },
        { 4.088707f, -0.135725f, -0.061479f, 0.202859f, 0.057373f, -0.845633f, 14.620341f, -2.54874f, 0.679957f, -0.139133f, -2.105556f, 0.114118f, 5.202879f, -1.275176f, -0.13117f, 2.698944f, 0.435235f },
        { 0.580409f, -0.071974f, 0.589719f, -1.064713f, -0.464862f, 0.023512f, -17.530853f, -2.17029f, 0.734382f, -0.21711f, -7.207237f, 0.357062f, 2.561168f, 1.222797f, 5.175122f, 1.173673f, -1.835116f },
        { 0.980973f, 7.178746f, -1.234747f, -0.234431f, 0.417933f, -0.638316f, -9.382731f, -0.245108f, -0.084778f, 0.08067f, -5.659464f, 1.070664f, 0.643559f, 0.374055f, 4.851454f, 2.868244f, -0.680713f },
        { -6.291804f, 0.994132f, -0.69177f, 0.111053f, -0.057581f, -0.035581f, 8.418344f, 0.395744f, -0.155293f, -0.109595f, -0.118813f, 4.452305f, -6.159562f, 3.572589f, 0.156528f, -3.880318f, -0.372955f },
        { 2.175601f, -0.325474f, 0.838677f, 0.476163f, -0.064966f, 0.591223f, 14.132387f, 1.018234f, 0.205456f, 0.03023f, 8.418609f, 9.864561f, 2.19051f, 3.271479f, 7.866568f, 5.221382f, 0.228929f },
        { -1.648053f, 0.657274f, 1.517966f, -0.481441f, 0.034717f, 0.496835f, 16.223347f, 3.495466f, 0.343493f, 0.09575f, 8.524861f, 4.257804f, 2.313797f, 7.497429f, -0.444451f, -2.319536f, -0.107125f },
        { -6.685941f, 0.061664f, 1.635535f, -0.50576f, 0.033912f, -1.855877f, 16.139376f, -1.313612f, -0.168372f, -0.171987f, 2.073178f, 2.242987f, 2.396102f, -5.008183f, -1.458033f, -5.252274f, -0.558001f },
        { 4.16152f, -1.45762f, 1.213235f, -0.575326f, -0.057439f, -1.53355f, -11.562911f, 0.863955f, 0.205835f, -0.209293f, 7.454952f, 0.656176f, 1.501157f, 0.09685f, 3.271791f, 5.009971f, 0.01903f },
        { -6.913048f, -1.252405f, -1.042013f, -0.608066f, -0.299587f, 0.265858f, -21.764965f, -0.689524f, 0.210404f, 0.057301f, 8.688942f, -0.782251f, 2.710148f, -3.147912f, 2.334792f, -4.595741f, 0.468975f },
        { -1.405267f, -2.313169f, 3.337496f, -0.092747f, 0.178211f, -0.511426f, -11.656535f, -2.965581f, -1.656282f, 0.011372f, -1.52417f, 2.826828f, -1.056437f, 0.112584f, -3.180365f, -1.951565f, -0.609844f },
    },
    { -1.757923f, 7.2109f, 0.236996f, 3.837595f, 0.598589f, -8.474004f, 0.320102f, 7.247847f, -1.267549f, -5.794663f, -12.522841f, -11.847719f, -3.262691f, -6.394617f, 2.179017f, -0.696998f },
    { 0.231298f, -0.445983f, -1.297757f, 0.110763f, 0.241752f, 0.153759f, 0.262699f, 0.425059f, 0.330891f, -0.280863f, 0.338161f, -0.243614f, -0.434423f, 0.283272f, -0.261702f, -0.310336f },
    -0.671943f
};

typedef struct d05_pending_slot {
    bool     valid;
    bool     has_x;
    bool     x_already_norm;
    uint32_t target_layer;
    uint32_t batch_k;
    uint16_t early_f16[Q4_D05_MAX_K * D05_EXPERTS];
    uint16_t x_f16[Q4_D05_MAX_K * D05_DIM];
} d05_pending_slot_t;

struct q4_d05_predictor {
    uint32_t           num_layers;
    uint16_t          *ring_h;        /* [num_layers][16][2048] L2-normalized FP16 (2.500 MiB) */
    uint16_t          *ring_err;      /* [num_layers][16][256]  mean-centered FP16 (0.3125 MiB) */
    uint8_t            ring_count[D05_MAX_LAY];
    uint8_t            ring_head[D05_MAX_LAY];
    uint64_t           ring_full_mask; /* bit target_layer (1..39) set iff ring_count[target_layer-1] >= 16 */
    d05_pending_slot_t pending[2];
};

/* ============================================================================
 * Portable + NEON IEEE-754 FP16 <-> FP32 & Kernel-Smoothed Correction
 * ============================================================================ */

static inline float d05_f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t d05_f32_to_f16_scalar(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rounded = (mant + half_bit + ((mant >> shift) & 1u) - 1u) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0u) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static void d05_unpack_f16(const uint16_t *src, float *dst, uint32_t n) {
    uint32_t i = 0u;
#if Q4_D05_USE_NEON
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t raw = vld1q_u16(src + i);
        float16x8_t h8 = vreinterpretq_f16_u16(raw);
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(h8));
        float32x4_t hi = vcvt_f32_f16(vget_high_f16(h8));
        vst1q_f32(dst + i,      lo);
        vst1q_f32(dst + i + 4u, hi);
    }
#endif
    for (; i < n; i++) {
        dst[i] = d05_f16_to_f32_scalar(src[i]);
    }
}

static void d05_pack_f16(const float *src, uint16_t *dst, uint32_t n) {
    uint32_t i = 0u;
#if Q4_D05_USE_NEON
    for (; i + 8u <= n; i += 8u) {
        float32x4_t lo = vld1q_f32(src + i);
        float32x4_t hi = vld1q_f32(src + i + 4u);
        float16x8_t h8 = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(h8));
    }
#endif
    for (; i < n; i++) {
        dst[i] = d05_f32_to_f16_scalar(src[i]);
    }
}

static float d05_dot_f32_f16(const float *a_f32, const uint16_t *b_f16, uint32_t n) {
    float acc = 0.0f;
    uint32_t i = 0u;
#if Q4_D05_USE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= n; i += 16u) {
        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(b_f16 + i));
        float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(b_f16 + i + 8u));
        s0 = vfmaq_f32(s0, vld1q_f32(a_f32 + i),       vcvt_f32_f16(vget_low_f16(h0)));
        s1 = vfmaq_f32(s1, vld1q_f32(a_f32 + i + 4u),  vcvt_f32_f16(vget_high_f16(h0)));
        s2 = vfmaq_f32(s2, vld1q_f32(a_f32 + i + 8u),  vcvt_f32_f16(vget_low_f16(h1)));
        s3 = vfmaq_f32(s3, vld1q_f32(a_f32 + i + 12u), vcvt_f32_f16(vget_high_f16(h1)));
    }
    float32x4_t sum4 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    acc = vaddvq_f32(sum4);
#endif
    for (; i < n; i++) {
        acc += a_f32[i] * d05_f16_to_f32_scalar(b_f16[i]);
    }
    return acc;
}

static void d05_axpy_f16_to_f32(float *dst_f32, float alpha, const uint16_t *src_f16, uint32_t n) {
    uint32_t i = 0u;
#if Q4_D05_USE_NEON
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 8u <= n; i += 8u) {
        float16x8_t h8 = vreinterpretq_f16_u16(vld1q_u16(src_f16 + i));
        float32x4_t d0 = vld1q_f32(dst_f32 + i);
        float32x4_t d1 = vld1q_f32(dst_f32 + i + 4u);
        d0 = vfmaq_f32(d0, va, vcvt_f32_f16(vget_low_f16(h8)));
        d1 = vfmaq_f32(d1, va, vcvt_f32_f16(vget_high_f16(h8)));
        vst1q_f32(dst_f32 + i,      d0);
        vst1q_f32(dst_f32 + i + 4u, d1);
    }
#endif
    for (; i < n; i++) {
        dst_f32[i] += alpha * d05_f16_to_f32_scalar(src_f16[i]);
    }
}

static void d05_l2_normalize_f32(float *v, uint32_t n) {
    float sum2 = 0.0f;
    uint32_t i = 0u;
#if Q4_D05_USE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t a0 = vld1q_f32(v + i);
        float32x4_t a1 = vld1q_f32(v + i + 4u);
        s0 = vfmaq_f32(s0, a0, a0);
        s1 = vfmaq_f32(s1, a1, a1);
    }
    sum2 = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++) sum2 += v[i] * v[i];
    float nrm = sqrtf(sum2);
    if (nrm > 1e-12f) {
        float inv = 1.0f / nrm;
        uint32_t j = 0u;
#if Q4_D05_USE_NEON
        float32x4_t vi = vdupq_n_f32(inv);
        for (; j + 8u <= n; j += 8u) {
            vst1q_f32(v + j,      vmulq_f32(vld1q_f32(v + j),      vi));
            vst1q_f32(v + j + 4u, vmulq_f32(vld1q_f32(v + j + 4u), vi));
        }
#endif
        for (; j < n; j++) v[j] *= inv;
    }
}

/* Exact O(N) top-9 threshold extractor over 256 logits (returns 8th and 9th largest) */
static void d05_top8_top9_256(const float *logits, float *out_top8, float *out_top9) {
    float top[9];
    for (int k = 0; k < 9; k++) top[k] = -1e30f;
    for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
        float v = logits[e];
        if (v > top[8]) {
            int pos = 8;
            while (pos > 0 && v > top[pos - 1]) {
                top[pos] = top[pos - 1];
                pos--;
            }
            top[pos] = v;
        }
    }
    *out_top8 = top[7];
    if (out_top9) *out_top9 = top[8];
}

/* ============================================================================
 * Public API
 * ============================================================================ */

q4_prefetch_d05_mode_t q4_parse_prefetch_d05_mode(const char *s, q4_prefetch_d05_mode_t def_val) {
    if (!s || !s[0]) return def_val;
    if (strcasecmp(s, "off") == 0 || strcmp(s, "0") == 0 || strcasecmp(s, "false") == 0) {
        return Q4_D05_OFF;
    }
    if (strcasecmp(s, "on") == 0 || strcmp(s, "1") == 0 || strcasecmp(s, "true") == 0) {
        return Q4_D05_ON;
    }
    if (strcasecmp(s, "auto") == 0) {
        return Q4_D05_AUTO;
    }
    return def_val;
}

const char *q4_prefetch_d05_mode_name(q4_prefetch_d05_mode_t m) {
    switch (m) {
        case Q4_D05_ON:   return "on";
        case Q4_D05_AUTO: return "auto";
        default:          return "off";
    }
}

q4_d05_predictor_t *q4_d05_predictor_create(uint32_t num_layers) {
    if (num_layers == 0u || num_layers > D05_MAX_LAY) num_layers = D05_MAX_LAY;
    q4_d05_predictor_t *pred = (q4_d05_predictor_t *)calloc(1, sizeof(*pred));
    if (!pred) return NULL;
    pred->num_layers = num_layers;

    const size_t h_bytes   = (size_t)num_layers * Q4_D05_ERR_RING_LEN * D05_DIM     * sizeof(uint16_t);
    const size_t err_bytes = (size_t)num_layers * Q4_D05_ERR_RING_LEN * D05_EXPERTS * sizeof(uint16_t);
    pred->ring_h   = (uint16_t *)calloc(1, h_bytes);
    pred->ring_err = (uint16_t *)calloc(1, err_bytes);
    if (!pred->ring_h || !pred->ring_err) {
        q4_d05_predictor_destroy(pred);
        return NULL;
    }
    return pred;
}

void q4_d05_predictor_destroy(q4_d05_predictor_t *pred) {
    if (!pred) return;
    free(pred->ring_h);
    free(pred->ring_err);
    free(pred);
}

void q4_d05_predictor_reset(q4_d05_predictor_t *pred) {
    if (!pred) return;
    memset(pred->ring_count, 0, sizeof(pred->ring_count));
    memset(pred->ring_head,  0, sizeof(pred->ring_head));
    pred->ring_full_mask  = 0ULL;
    pred->pending[0].valid = false;
    pred->pending[1].valid = false;
}

uint64_t q4_d05_predictor_ring_full_mask(const q4_d05_predictor_t *pred) {
    return pred ? pred->ring_full_mask : 0ULL;
}

float q4_d05_mlp_score(const float feats[Q4_D05_NUM_FEATS],
                       uint32_t batch_k,
                       float *out_thr) {
    const q4_d05_mlp_weights_t *w =
        (batch_k <= 1u) ? &k_d05_mlp_k1 :
        (batch_k <= 4u) ? &k_d05_mlp_k4 : &k_d05_mlp_k8;
    if (out_thr) *out_thr = w->logit_thr;

    float out = w->b2;
    for (uint32_t h = 0u; h < Q4_D05_MLP_HID; h++) {
        float acc = w->b1[h];
        const float *row = w->w1[h];
        for (uint32_t j = 0u; j < Q4_D05_NUM_FEATS; j++) {
            acc += row[j] * feats[j];
        }
        if (acc > 0.0f) {
            out += w->w2[h] * acc;
        }
    }
    return out;
}

void q4_d05_predictor_update_direct(q4_d05_predictor_t *pred,
                                    uint32_t target_layer,
                                    uint32_t batch_k,
                                    const uint16_t *x_norm_f16,
                                    const uint16_t *actual_logits_f16,
                                    const uint16_t *early_logits_f16) {
    if (!pred || target_layer < 1u || target_layer >= pred->num_layers) return;
    if (!x_norm_f16 || !actual_logits_f16 || !early_logits_f16) return;
    if (batch_k == 0u) return;
    if (batch_k > Q4_D05_MAX_K) batch_k = Q4_D05_MAX_K;

    const uint32_t l_src = target_layer - 1u;
    float x_row[D05_DIM];
    float a_row[D05_EXPERTS];
    float e_row[D05_EXPERTS];
    float d_row[D05_EXPERTS];

    for (uint32_t t = 0u; t < batch_k; t++) {
        const uint32_t slot = (uint32_t)pred->ring_head[l_src];
        d05_unpack_f16(x_norm_f16 + (size_t)t * D05_DIM, x_row, D05_DIM);
        d05_l2_normalize_f32(x_row, D05_DIM);
        uint16_t *dst_h = pred->ring_h + ((size_t)l_src * Q4_D05_ERR_RING_LEN + slot) * D05_DIM;
        d05_pack_f16(x_row, dst_h, D05_DIM);

        d05_unpack_f16(actual_logits_f16 + (size_t)t * D05_EXPERTS, a_row, D05_EXPERTS);
        d05_unpack_f16(early_logits_f16  + (size_t)t * D05_EXPERTS, e_row, D05_EXPERTS);
        float mean_d = 0.0f;
        for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
            d_row[e] = a_row[e] - e_row[e];
            mean_d += d_row[e];
        }
        mean_d *= (1.0f / (float)D05_EXPERTS);
        for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
            d_row[e] -= mean_d;
        }
        uint16_t *dst_e = pred->ring_err + ((size_t)l_src * Q4_D05_ERR_RING_LEN + slot) * D05_EXPERTS;
        d05_pack_f16(d_row, dst_e, D05_EXPERTS);

        pred->ring_head[l_src] = (uint8_t)((slot + 1u) & (Q4_D05_ERR_RING_LEN - 1u));
        if (pred->ring_count[l_src] < Q4_D05_ERR_RING_LEN) {
            pred->ring_count[l_src]++;
            if (pred->ring_count[l_src] >= Q4_D05_ERR_RING_LEN && target_layer < 64u) {
                pred->ring_full_mask |= (1ULL << target_layer);
            }
        }
    }
}

bool q4_d05_predictor_wants_actual(const q4_d05_predictor_t *pred, uint32_t actual_layer) {
    if (!pred || actual_layer < 1u || actual_layer >= pred->num_layers) return false;
    const d05_pending_slot_t *ps = &pred->pending[actual_layer & 1u];
    return ps->valid && ps->has_x && (ps->target_layer == actual_layer);
}

bool q4_d05_predictor_on_actual(q4_d05_predictor_t *pred,
                                uint32_t actual_layer,
                                uint32_t actual_batch_k,
                                const uint16_t *actual_logits_f16) {
    if (!pred || !actual_logits_f16 || actual_layer < 1u || actual_layer >= pred->num_layers) {
        return false;
    }
    d05_pending_slot_t *ps = &pred->pending[actual_layer & 1u];
    if (!ps->valid || ps->target_layer != actual_layer) {
        return false;
    }
    ps->valid = false;
    if (!ps->has_x) {
        return false;
    }
    uint32_t k = (actual_batch_k < ps->batch_k) ? actual_batch_k : ps->batch_k;
    if (k == 0u) return false;
    if (k > Q4_D05_MAX_K) k = Q4_D05_MAX_K;
    if (ps->x_already_norm) {
        /* #1038: Fast path — x_norm_f16 was already L2-normalized by DSP HVX or predict();
         * copy FP16 row directly to ring_h (0 unpack/sqrt/div/repack over 16,384 floats!). */
        const uint32_t l_src = actual_layer - 1u;
        float a_row[D05_EXPERTS];
        float e_row[D05_EXPERTS];
        float d_row[D05_EXPERTS];
        for (uint32_t t = 0u; t < k; t++) {
            const uint32_t slot = (uint32_t)pred->ring_head[l_src];
            uint16_t *dst_h = pred->ring_h + ((size_t)l_src * Q4_D05_ERR_RING_LEN + slot) * D05_DIM;
            memcpy(dst_h, ps->x_f16 + (size_t)t * D05_DIM, D05_DIM * sizeof(uint16_t));

            d05_unpack_f16(actual_logits_f16 + (size_t)t * D05_EXPERTS, a_row, D05_EXPERTS);
            d05_unpack_f16(ps->early_f16     + (size_t)t * D05_EXPERTS, e_row, D05_EXPERTS);
            float mean_d = 0.0f;
            for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
                d_row[e] = a_row[e] - e_row[e];
                mean_d += d_row[e];
            }
            mean_d *= (1.0f / (float)D05_EXPERTS);
            for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
                d_row[e] -= mean_d;
            }
            uint16_t *dst_e = pred->ring_err + ((size_t)l_src * Q4_D05_ERR_RING_LEN + slot) * D05_EXPERTS;
            d05_pack_f16(d_row, dst_e, D05_EXPERTS);

            pred->ring_head[l_src] = (uint8_t)((slot + 1u) & (Q4_D05_ERR_RING_LEN - 1u));
            if (pred->ring_count[l_src] < Q4_D05_ERR_RING_LEN) {
                pred->ring_count[l_src]++;
                if (pred->ring_count[l_src] >= Q4_D05_ERR_RING_LEN && actual_layer < 64u) {
                    pred->ring_full_mask |= (1ULL << actual_layer);
                }
            }
        }
        return true;
    }
    q4_d05_predictor_update_direct(pred, actual_layer, k, ps->x_f16, actual_logits_f16, ps->early_f16);
    return true;
}

uint32_t q4_d05_predictor_extract_features(q4_d05_predictor_t *pred,
                                           uint32_t target_layer,
                                           uint32_t batch_k,
                                           const uint16_t *early_logits_f16,
                                           const uint16_t *x_norm_f16,
                                           const uint8_t  *resident_mask256,
                                           uint16_t       *out_pool_eids,
                                           float          *out_feats_12x17,
                                           bool           *out_short_circuited) {
    if (out_short_circuited) *out_short_circuited = false;
    if (!pred || !early_logits_f16 || !resident_mask256 || !out_pool_eids || !out_feats_12x17) {
        return 0u;
    }
    if (target_layer < 1u || target_layer >= pred->num_layers || batch_k == 0u) return 0u;
    if (batch_k > Q4_D05_MAX_K) batch_k = Q4_D05_MAX_K;

    const uint32_t l_src  = target_layer - 1u;
    const uint32_t n_hist = (uint32_t)pred->ring_count[l_src];

    float early[Q4_D05_MAX_K][D05_EXPERTS];
    float margins[Q4_D05_MAX_K][D05_EXPERTS];
    float top8_th[Q4_D05_MAX_K];
    float top9_th[Q4_D05_MAX_K];
    float best_m[D05_EXPERTS];

    for (uint32_t e = 0u; e < D05_EXPERTS; e++) best_m[e] = -1e30f;

    float top8_sum = 0.0f;
    float sep_sum  = 0.0f;
    for (uint32_t t = 0u; t < batch_k; t++) {
        d05_unpack_f16(early_logits_f16 + (size_t)t * D05_EXPERTS, early[t], D05_EXPERTS);
        d05_top8_top9_256(early[t], &top8_th[t], &top9_th[t]);
        top8_sum += top8_th[t];
        sep_sum  += (top8_th[t] - top9_th[t]);
        for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
            float m = early[t][e] - top8_th[t];
            margins[t][e] = m;
            if (m > best_m[e]) best_m[e] = m;
        }
    }

    /* Count resident experts & select top P=12 uncached candidates sorted descending by best_m */
    uint32_t res_cnt = 0u;
    uint16_t pool[Q4_D05_MAX_CANDS];
    float    pool_m[Q4_D05_MAX_CANDS];
    uint32_t m_cnt = 0u;
    for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
        if (resident_mask256[e]) {
            res_cnt++;
            continue;
        }
        float bm = best_m[e];
        if (m_cnt < Q4_D05_MAX_CANDS) {
            uint32_t pos = m_cnt++;
            while (pos > 0u && bm > pool_m[pos - 1u]) {
                pool_m[pos] = pool_m[pos - 1u];
                pool[pos]   = pool[pos - 1u];
                pos--;
            }
            pool_m[pos] = bm;
            pool[pos]   = (uint16_t)e;
        } else if (bm > pool_m[Q4_D05_MAX_CANDS - 1u]) {
            uint32_t pos = Q4_D05_MAX_CANDS - 1u;
            while (pos > 0u && bm > pool_m[pos - 1u]) {
                pool_m[pos] = pool_m[pos - 1u];
                pool[pos]   = pool[pos - 1u];
                pos--;
            }
            pool_m[pos] = bm;
            pool[pos]   = (uint16_t)e;
        }
    }
    if (m_cnt == 0u) {
        if (out_short_circuited) *out_short_circuited = true;
        return 0u;
    }

    /* Exact Anemll v0.1.5 pre-SGEMM short-circuit */
    if (n_hist >= Q4_D05_ERR_RING_LEN && pool_m[0] < Q4_D05_SHORT_CIRCUIT_MARGIN) {
        if (out_short_circuited) *out_short_circuited = true;
        return 0u;
    }

    /* Kernel-smoothed residual correction via 2 tiny NEON matmuls */
    float corrected[Q4_D05_MAX_K][D05_EXPERTS];
    float corr_margins[Q4_D05_MAX_K][D05_EXPERTS];
    float last_err_vec[D05_EXPERTS];
    float max_cos  = 0.0f;
    float has_hist = (n_hist > 0u) ? 1.0f : 0.0f;

    if (n_hist > 0u && x_norm_f16 != NULL) {
        const uint16_t *layer_h   = pred->ring_h   + (size_t)l_src * Q4_D05_ERR_RING_LEN * D05_DIM;
        const uint16_t *layer_err = pred->ring_err + (size_t)l_src * Q4_D05_ERR_RING_LEN * D05_EXPERTS;
        float xh[D05_DIM];
        bool first_cos = true;

        for (uint32_t t = 0u; t < batch_k; t++) {
            d05_unpack_f16(x_norm_f16 + (size_t)t * D05_DIM, xh, D05_DIM);
            d05_l2_normalize_f32(xh, D05_DIM);

            float cos_row[Q4_D05_ERR_RING_LEN];
            float w_max = -1e30f;
            for (uint32_t r = 0u; r < n_hist; r++) {
                float c = d05_dot_f32_f16(xh, layer_h + (size_t)r * D05_DIM, D05_DIM);
                cos_row[r] = c;
                if (first_cos || c > max_cos) { max_cos = c; first_cos = false; }
                float wr = 8.0f * c;
                if (wr > w_max) w_max = wr;
            }
            float sim[Q4_D05_ERR_RING_LEN];
            float ssum = 0.0f;
            for (uint32_t r = 0u; r < n_hist; r++) {
                sim[r] = expf(8.0f * cos_row[r] - w_max);
                ssum += sim[r];
            }
            float inv_s = (ssum > 0.0f) ? (1.0f / ssum) : 0.0f;
            memcpy(corrected[t], early[t], D05_EXPERTS * sizeof(float));
            for (uint32_t r = 0u; r < n_hist; r++) {
                d05_axpy_f16_to_f32(corrected[t], sim[r] * inv_s,
                                    layer_err + (size_t)r * D05_EXPERTS, D05_EXPERTS);
            }
        }
        const uint32_t last_slot = ((uint32_t)pred->ring_head[l_src] + Q4_D05_ERR_RING_LEN - 1u) &
                                   (Q4_D05_ERR_RING_LEN - 1u);
        d05_unpack_f16(layer_err + (size_t)last_slot * D05_EXPERTS, last_err_vec, D05_EXPERTS);
    } else {
        memcpy(corrected, early, (size_t)batch_k * D05_EXPERTS * sizeof(float));
        memset(last_err_vec, 0, sizeof(last_err_vec));
        has_hist = 0.0f;
    }

    for (uint32_t t = 0u; t < batch_k; t++) {
        float ctop8 = 0.0f;
        d05_top8_top9_256(corrected[t], &ctop8, NULL);
        for (uint32_t e = 0u; e < D05_EXPERTS; e++) {
            corr_margins[t][e] = corrected[t][e] - ctop8;
        }
    }

    const float inv_k       = 1.0f / (float)batch_k;
    const float top8_b_mean = top8_sum * inv_k;
    const float sep_mean    = sep_sum  * inv_k;
    const float cached_frac = (float)res_cnt * (1.0f / (float)D05_EXPERTS);
    const float layer_norm  = (float)l_src / 39.0f;
    const float is_qsa      = (((l_src + 1u) % 4u) == 3u) ? 1.0f : 0.0f;
    const float fk          = (float)batch_k;

    for (uint32_t ci = 0u; ci < m_cnt; ci++) {
        const uint16_t eid = pool[ci];
        out_pool_eids[ci] = eid;

        float f_best   = -1e30f;
        float f_second = -1e30f;
        float m_sum    = 0.0f;
        float f_votes  = 0.0f;
        float f_near   = 0.0f;
        float f_cbest  = -1e30f;
        float f_cvotes = 0.0f;

        for (uint32_t t = 0u; t < batch_k; t++) {
            float mv = margins[t][eid];
            if (mv >= f_best) {
                f_second = f_best;
                f_best   = mv;
            } else if (mv > f_second) {
                f_second = mv;
            }
            m_sum += mv;
            if (mv >= 0.0f)   f_votes += 1.0f;
            if (mv >= -0.25f) f_near  += 1.0f;

            float cmv = corr_margins[t][eid];
            if (cmv > f_cbest) f_cbest = cmv;
            if (cmv >= 0.0f)   f_cvotes += 1.0f;
        }
        if (batch_k < 2u) {
            f_second = f_best - 2.0f;
        }
        float *f = out_feats_12x17 + (size_t)ci * Q4_D05_NUM_FEATS;
        f[0]  = f_best;
        f[1]  = f_second;
        f[2]  = m_sum * inv_k;
        f[3]  = f_votes;
        f[4]  = f_near;
        f[5]  = top8_b_mean;
        f[6]  = sep_mean;
        f[7]  = layer_norm;
        f[8]  = is_qsa;
        f[9]  = fk;
        f[10] = cached_frac;
        f[11] = has_hist;
        f[12] = last_err_vec[eid];
        f[13] = max_cos;
        f[14] = f_cbest - f_best;
        f[15] = f_cbest;
        f[16] = f_cvotes;
    }
    return m_cnt;
}

uint32_t q4_d05_predictor_predict(q4_d05_predictor_t *pred,
                                  uint32_t target_layer,
                                  uint32_t batch_k,
                                  uint32_t flags,
                                  const q4_d05_cand_t *cands,
                                  uint32_t n_cands,
                                  const uint16_t *early_logits_f16,
                                  const uint16_t *x_norm_f16,
                                  const uint8_t  *resident_mask256,
                                  uint16_t       *out_eids,
                                  uint32_t        max_out,
                                  bool           *out_short_circuited) {
    if (out_short_circuited) *out_short_circuited = false;
    if (!pred || !early_logits_f16 || !resident_mask256 || !out_eids || max_out == 0u) return 0u;
    if (target_layer < 1u || target_layer >= pred->num_layers || batch_k == 0u) return 0u;
    if (batch_k > Q4_D05_MAX_K) batch_k = Q4_D05_MAX_K;

    const uint32_t l_src = target_layer - 1u;

    /* Fast <200 ns pre-SGEMM short-circuit using DSP CL0 summary (0 FP16 unpack!) */
    if ((flags & Q4_D05_FLAG_SHORT_CIRCUITED) != 0u) {
        pred->pending[target_layer & 1u].valid = false;
        if (out_short_circuited) *out_short_circuited = true;
        return 0u;
    }
    if (cands != NULL && n_cands == 0u) {
        if (out_short_circuited) *out_short_circuited = true;
        return 0u;
    }
    if (cands != NULL && n_cands > 0u && pred->ring_count[l_src] >= Q4_D05_ERR_RING_LEN) {
        const float top_m = (float)cands[0].margin_q8_8 * (1.0f / 256.0f);
        if (top_m < Q4_D05_SHORT_CIRCUIT_MARGIN) {
            pred->pending[target_layer & 1u].valid = false;
            if (out_short_circuited) *out_short_circuited = true;
            return 0u;
        }
    }

    /* Snapshot pending early + x_norm for upcoming actual_seq ErrorHistoryRing update.
     * DSP packs L2-normalized x_norm_f16 via HVX when flags has no custom override, and
     * even if caller passes unnormalized x_norm_f16 in unit tests, normalize once here
     * when ring_count == 0 or reuse normalized row in on_actual! */
    d05_pending_slot_t *ps = &pred->pending[target_layer & 1u];
    ps->valid          = true;
    ps->has_x          = (x_norm_f16 != NULL);
    ps->x_already_norm = false;
    ps->target_layer   = target_layer;
    ps->batch_k        = batch_k;
    memcpy(ps->early_f16, early_logits_f16, (size_t)batch_k * D05_EXPERTS * sizeof(uint16_t));
    if (x_norm_f16) {
        /* When called with DSP mailbox (cands != NULL), x_norm_f16 is already unit-norm FP16
         * from q4_hvx_sum_sq_f32_v81 + q4_hvx_f32_to_f16_scale_256_v81! */
        memcpy(ps->x_f16, x_norm_f16, (size_t)batch_k * D05_DIM * sizeof(uint16_t));
        ps->x_already_norm = (cands != NULL);
    }

    uint16_t pool_eids[Q4_D05_MAX_CANDS];
    float    feats[Q4_D05_MAX_CANDS * Q4_D05_NUM_FEATS];
    bool     sc = false;
    uint32_t m_cnt = q4_d05_predictor_extract_features(
        pred, target_layer, batch_k, early_logits_f16, x_norm_f16,
        resident_mask256, pool_eids, feats, &sc);
    if (sc || m_cnt == 0u) {
        if (out_short_circuited) *out_short_circuited = sc;
        return 0u;
    }

    /* Score candidates with K1/K4/K8 calibrated 305-param MLP, filter >= logit_thr, sort descending */
    uint16_t pass_eids[Q4_D05_MAX_CANDS];
    float    pass_sc[Q4_D05_MAX_CANDS];
    uint32_t n_pass = 0u;
    for (uint32_t ci = 0u; ci < m_cnt; ci++) {
        float thr = 0.0f;
        float sc_val = q4_d05_mlp_score(feats + (size_t)ci * Q4_D05_NUM_FEATS, batch_k, &thr);
        if (sc_val >= thr) {
            uint32_t pos = n_pass++;
            while (pos > 0u && sc_val > pass_sc[pos - 1u]) {
                pass_sc[pos]   = pass_sc[pos - 1u];
                pass_eids[pos] = pass_eids[pos - 1u];
                pos--;
            }
            pass_sc[pos]   = sc_val;
            pass_eids[pos] = pool_eids[ci];
        }
    }

    uint32_t cap = max_out;
    if (cap > D05_CAP_OUT) cap = D05_CAP_OUT;
    if (n_pass > cap) n_pass = cap;
    for (uint32_t i = 0u; i < n_pass; i++) {
        out_eids[i] = pass_eids[i];
    }
    return n_pass;
}

/* ============================================================================
 * v2.0 (#1222 Anemll v0.1.5): Hot-Cache Auto-Disable Hysteresis Gate
 *   - Pauses D0.5 host planning when rolling EMA misses/layer < 1.75 (SLRU >= ~92%)
 *   - Resumes immediately on EMA > 2.15 OR sudden cold spike (>= 4 misses/layer)
 * ============================================================================ */

void q4_d05_hot_gate_init(q4_d05_hot_gate_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->ema_misses = Q4_D05_HOT_GATE_INIT_EMA;
    g->paused     = false;
}

bool q4_d05_hot_gate_observe(q4_d05_hot_gate_t *g, uint32_t layer_misses) {
    if (!g) return false;
    g->ema_misses = (1.0 - Q4_D05_HOT_GATE_ALPHA) * g->ema_misses +
                    Q4_D05_HOT_GATE_ALPHA * (double)layer_misses;
    if (!g->paused) {
        if (g->ema_misses < Q4_D05_HOT_GATE_PAUSE_THR &&
            layer_misses < Q4_D05_HOT_GATE_SPIKE_MISSES) {
            g->paused = true;
            g->pauses++;
        }
    } else {
        if (layer_misses >= Q4_D05_HOT_GATE_SPIKE_MISSES ||
            g->ema_misses > Q4_D05_HOT_GATE_RESUME_THR) {
            g->paused = false;
            g->resumes++;
        }
    }
    return g->paused;
}

bool q4_d05_hot_gate_is_paused(const q4_d05_hot_gate_t *g) {
    return (g != NULL) && g->paused;
}

/* EG-B4 (#1655): Zero-shot L->L+1 hc_ffn + router cold-miss filter.
 * Selects up to min(max_out, Q4_D05_ZERO_SHOT_MAX_MISSES = 4) unique cold (non-resident)
 * experts in DSP-ranked order, skipping all T1+T2 resident experts with 0 extra RAM. */
uint32_t q4_d05_filter_zero_shot_hints(const q4_d05_cand_t *cands,
                                       uint32_t n_cands,
                                       const uint8_t resident_mask256[256],
                                       uint16_t *out_eids,
                                       uint32_t max_out) {
    if (!cands || n_cands == 0u || !resident_mask256 || !out_eids || max_out == 0u) return 0u;
    uint32_t lim = max_out;
    if (lim > Q4_D05_ZERO_SHOT_MAX_MISSES) lim = Q4_D05_ZERO_SHOT_MAX_MISSES;
    if (n_cands > Q4_D05_MAX_CANDS) n_cands = Q4_D05_MAX_CANDS;

    uint64_t seen[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < n_cands && out_n < lim; i++) {
        const uint16_t eid = cands[i].eid;
        if (eid >= D05_EXPERTS) continue;
        if (resident_mask256[eid] != 0u) continue;
        const uint64_t bit = 1ULL << (eid & 63u);
        if ((seen[eid >> 6] & bit) != 0ULL) continue;
        seen[eid >> 6] |= bit;
        out_eids[out_n++] = eid;
    }
    return out_n;
}
