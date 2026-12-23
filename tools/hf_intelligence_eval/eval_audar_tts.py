#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_audar_tts.py — Bilingual Voice TTS Side-by-Side Benchmark (EN + MSA AR +
Gulf/Saudi AR) comparing untouched upstream `audarai/Audar-TTS-V1-Flash` (FP32)
+ `neuphonic/neucodec` (FP32) against shipped `audar_tts_v1_flash_neucodec_q8.q4aud`
via bare-metal C11 `q4-audio-host`, scored by independent
`CohereLabs/cohere-transcribe-2.0` (2B FP16) round-trip WER/CER.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)

UTTERANCES = [
    ("en", "demo_male_1", "Welcome to Harmony. Everything is running privately on your phone without any cloud connection."),
    ("en", "demo_male_1", "The weather in Riyadh today is clear and sunny with a light breeze in the evening."),
    ("en", "demo_male_1", "Please schedule a meeting with the engineering team tomorrow morning at nine thirty."),
    ("en", "demo_male_1", "Quantum computing uses superposition and entanglement to solve complex optimization problems."),
    ("en", "demo_male_1", "Could you summarize the main points from this financial report in three short sentences?"),
    ("en", "demo_male_1", "Our flight departs from terminal two at seven forty five, so we should leave early."),
    ("en", "demo_male_1", "Thank you for your patience. Your updated package has been verified and is ready to use."),
    ("en", "demo_male_1", "Freshly roasted Arabic coffee with cardamom is traditionally served alongside sweet dates."),
    ("en", "demo_male_1", "Hardware quantization reduces memory bandwidth while preserving full conversational quality."),
    ("en", "demo_male_1", "Let us review the benchmark numbers carefully before publishing the final release."),
    ("ar_msa", "demo_female_1", "مرحباً بك في هارموني، جميع النماذج الذكية تعمل مباشرة على جهازك بخصوصية تامة."),
    ("ar_msa", "demo_female_1", "تعد مدينة الرياض عاصمة المملكة العربية السعودية ومركزاً رئيسياً للابتكار والتقنية."),
    ("ar_msa", "demo_female_1", "يرجى تذكيري بموعد الاجتماع الهندسي غداً في تمام الساعة التاسعة صباحاً."),
    ("ar_msa", "demo_female_1", "تتميز اللغة العربية بجمال خطها وثراء مفرداتها ودقة تراكيبها النحوية."),
    ("ar_msa", "demo_female_1", "الذكاء الاصطناعي المحلي يحمي بياناتك الشخصية ويعمل بسرعة عالية حتى بدون إنترنت."),
    ("ar_msa", "demo_female_1", "ينص قانون حفظ الطاقة على أن الطاقة لا تفنى ولا تستحدث من عدم ولكن تتحول من صورة لأخرى."),
    ("ar_msa", "demo_female_1", "هل يمكنك تلخيص هذا المقال العلمي في ثلاث نقاط واضحة ومختصرة؟"),
    ("ar_msa", "demo_female_1", "أظهر التقرير المالي الجديد نمواً ملحوظاً في قطاع الحوسبة السحابية والهواتف الذكية."),
    ("ar_msa", "demo_female_1", "تُقدَّم القهوة العربية الأصيلة مع الهيل والتمر تعبيراً عن الكرم وحسن الضيافة."),
    ("ar_msa", "demo_female_1", "شكراً لثقتك بنا، لقد تم التحقق من جميع الملفات بنجاح وأصبح النظام جاهزاً للعمل."),
    ("ar_gulf", "demo_female_1", "هلا والله، وش أخبارك اليوم؟ إن شاء الله أمورك كلها طيبة وبخير."),
    ("ar_gulf", "demo_female_1", "الجو اليوم في الرياض مرة حلو بالليل، ينفع نطلع نتقهوى مع الشباب."),
    ("ar_gulf", "demo_female_1", "يا ليت تذكرني بكرة الصبح عشان نخلص الشغل بدري قبل الزحمة."),
    ("ar_gulf", "demo_female_1", "ما شاء الله التطبيق شغال بسرعة ممتازة وما يحتاج نت أبد، كل شي على الجوال."),
    ("ar_gulf", "demo_female_1", "يعطيك العافية على المجهود الكبير، فعلاً النتيجة طالعة أحلى مما توقعنا."),
    ("ar_gulf", "demo_female_1", "ودي أسألك عن أفضل مكان يبيع قهوة عربية محمصة طازجة في شمال الرياض."),
    ("ar_gulf", "demo_female_1", "لا تشيل هم، الموضوع بسيط وبنحله خطوة بخطوة لين يضبط مية بالمية."),
    ("ar_gulf", "demo_female_1", "أبشر بعزك، الحين أجهز لك التقرير كامل وأرسل لك الملخص على طول."),
    ("ar_gulf", "demo_female_1", "الصوت واضح مرة وطبيعي كأن شخص حقيقي يتكلم معك بدون أي تقطيع."),
    ("ar_gulf", "demo_female_1", "خلنا نتأكد من كل الأرقام والاختبارات أول قبل ما ننشر النسخة الجديدة."),
]


def norm_text(s: str, lang: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").strip()
    if lang.startswith("ar"):
        s = AR_DIACRITICS.sub("", s)
        s = re.sub(r"[إأآا]", "ا", s)
        s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
        s = PUNCT_RE.sub(" ", s)
    else:
        s = PUNCT_RE.sub(" ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


class ExactNeuCodecFP32Decoder:
    def __init__(self, pt_path: str, device: str = "cuda:0"):
        self.device = torch.device(device)
        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and "state_dict" in raw:
            raw = raw["state_dict"]
        sd, seen = {}, set()
        for k in list(raw.keys()):
            if k.endswith(".weight_g"):
                base = k[:-9]
                vk = base + ".weight_v"
                if vk in raw:
                    g, v = raw[k].float(), raw[vk].float()
                    norm = v.reshape(v.shape[0], -1).norm(dim=1).view([-1] + [1] * (v.ndim - 1)).clamp(min=1e-12)
                    sd[base + ".weight"] = (v * (g / norm)).to(self.device)
                    seen.update((k, vk))
        for k, v in raw.items():
            if k not in seen and hasattr(v, "float") and k.startswith(("generator.", "fc_post_a.")):
                sd[k] = v.float().to(self.device)
        self.sd = sd
        self.n_fft, self.hop = 1920, 480
        self.win = torch.hann_window(self.n_fft, device=self.device)

    def _resnet(self, x: torch.Tensor, pfx: str) -> torch.Tensor:
        h = F.conv1d(F.silu(F.group_norm(x, 32, self.sd[f"{pfx}.norm1.weight"], self.sd[f"{pfx}.norm1.bias"], eps=1e-6)),
                     self.sd[f"{pfx}.conv1.weight"], self.sd[f"{pfx}.conv1.bias"], padding=1)
        h = F.conv1d(F.silu(F.group_norm(h, 32, self.sd[f"{pfx}.norm2.weight"], self.sd[f"{pfx}.norm2.bias"], eps=1e-6)),
                     self.sd[f"{pfx}.conv2.weight"], self.sd[f"{pfx}.conv2.bias"], padding=1)
        return x + h

    @torch.no_grad()
    def decode(self, codes: list[int]) -> np.ndarray:
        T = len(codes)
        c = torch.tensor(codes, dtype=torch.long, device=self.device) & 0xFFFF
        z = (((c[:, None] >> (torch.arange(8, device=self.device)[None, :] * 2)) & 3).float() - 2.0) * 0.5
        h = F.linear(z, self.sd["generator.quantizer.project_out.weight"], self.sd.get("generator.quantizer.project_out.bias"))
        h = F.linear(h, self.sd["fc_post_a.weight"], self.sd.get("fc_post_a.bias"))
        x = F.conv1d(h.transpose(0, 1).unsqueeze(0), self.sd["generator.backbone.embed.weight"], self.sd["generator.backbone.embed.bias"], padding=3)
        x = self._resnet(self._resnet(x, "generator.backbone.prior_net.0"), "generator.backbone.prior_net.1").squeeze(0).transpose(0, 1)
        D, H, HD = 1024, 16, 64
        for l in range(12):
            lp = f"generator.backbone.transformers.{l}"
            xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.sd[f"{lp}.att_norm.weight"]
            q, k, v = F.linear(xn, self.sd[f"{lp}.att.c_attn.weight"]).split(D, dim=-1)
            att = F.scaled_dot_product_attention(
                q.view(T, H, HD).transpose(0, 1).unsqueeze(0),
                k.view(T, H, HD).transpose(0, 1).unsqueeze(0),
                v.view(T, H, HD).transpose(0, 1).unsqueeze(0),
                is_causal=False,
            ).squeeze(0).transpose(0, 1).contiguous().view(T, D)
            x = x + F.linear(att, self.sd[f"{lp}.att.c_proj.weight"])
            xn2 = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.sd[f"{lp}.ffn_norm.weight"]
            x = x + F.linear(F.silu(F.linear(xn2, self.sd[f"{lp}.mlp.fc1.weight"])), self.sd[f"{lp}.mlp.fc2.weight"])
        x = self._resnet(self._resnet(x.transpose(0, 1).unsqueeze(0), "generator.backbone.post_net.0"), "generator.backbone.post_net.1").squeeze(0).transpose(0, 1)
        x = F.layer_norm(x, (D,), self.sd["generator.backbone.final_layer_norm.weight"], self.sd["generator.backbone.final_layer_norm.bias"], eps=1e-6)
        out = F.linear(x, self.sd["generator.head.out.weight"], self.sd["generator.head.out.bias"])
        n_bins = self.n_fft // 2 + 1
        mag = torch.exp(out[:, :n_bins].clamp(max=10.0)).clamp(max=100.0)
        ph = out[:, n_bins:]
        spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
        frames = torch.fft.irfft(spec, n=self.n_fft) * self.win[None, :]
        pad = (self.n_fft - self.hop) // 2
        full_len = (T - 1) * self.hop + self.n_fft
        acc = torch.zeros(full_len, dtype=torch.float64, device=self.device)
        env = torch.zeros(full_len, dtype=torch.float64, device=self.device)
        win2 = self.win.double() ** 2
        for ti in range(T):
            s = ti * self.hop
            acc[s : s + self.n_fft] += frames[ti].double()
            env[s : s + self.n_fft] += win2
        return (acc / env.clamp(min=1e-11))[pad : full_len - pad].float().clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-bin", required=True)
    ap.add_argument("--q4aud", required=True)
    ap.add_argument("--neucodec-pt", required=True)
    ap.add_argument("--voices-json", required=True)
    ap.add_argument("--audar-repo", default="audarai/Audar-TTS-V1-Flash")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voices = {v["name"]: v for v in json.loads(Path(args.voices_json).read_text(encoding="utf-8"))}

    def _c11(item):
        i, (lang, vname, text) = item
        wp = out_dir / f"harmony_{i:02d}_{lang}.wav"
        p = subprocess.run(
            [args.audio_bin, "--tts", args.q4aud, "--text", text, "--lang", f"voice={vname}", "--out", str(wp), "--threads", "6"],
            capture_output=True, text=True, timeout=180,
        )
        ok = p.returncode == 0 and wp.is_file()
        a, sr = sf.read(str(wp), dtype="float32") if ok else (np.zeros(1, dtype=np.float32), 24000)
        return {"path": str(wp), "ok": ok, "dur_s": round(len(a) / float(sr), 2), "rms": round(float(np.sqrt(np.mean(a ** 2))), 4)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        harm_wavs = list(ex.map(_c11, enumerate(UTTERANCES)))

    try:
        tok = AutoTokenizer.from_pretrained(args.audar_repo, subfolder="transformers")
        llm = AutoModelForCausalLM.from_pretrained(args.audar_repo, subfolder="transformers", torch_dtype=torch.float32).to(args.device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.audar_repo)
        llm = AutoModelForCausalLM.from_pretrained(args.audar_repo, torch_dtype=torch.float32).to(args.device).eval()
    codec = ExactNeuCodecFP32Decoder(args.neucodec_pt, device=args.device)
    sys_pfx = tok.encode("user: Convert the text to speech:", add_special_tokens=False)
    assist = tok.encode("\nassistant:", add_special_tokens=False)
    orig_wavs = []
    torch.manual_seed(42)
    for i, (lang, vname, text) in enumerate(UTTERANCES):
        v = voices[vname]
        prompt = (
            sys_pfx
            + [217652] + tok.encode(v["ref_text"], add_special_tokens=False)
            + [217653, 217654] + [151671 + int(c) for c in v["ref_codes"]]
            + [217655, 217656] + tok.encode(text, add_special_tokens=False)
            + [217657] + assist + [217658]
        )
        with torch.no_grad():
            gen = llm.generate(
                torch.tensor([prompt], dtype=torch.long, device=args.device),
                max_new_tokens=600, min_new_tokens=20, do_sample=True,
                temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1,
                eos_token_id=217659, pad_token_id=217659,
            )
        codes = [t - 151671 for t in gen[0, len(prompt) :].tolist() if 151671 <= t < 151671 + 65536]
        wp = out_dir / f"upstream_{i:02d}_{lang}.wav"
        if codes:
            pcm = codec.decode(codes)
            sf.write(str(wp), pcm, 24000)
            orig_wavs.append({"path": str(wp), "ok": True, "dur_s": round(len(pcm) / 24000.0, 2), "rms": round(float(np.sqrt(np.mean(pcm ** 2))), 4)})
        else:
            orig_wavs.append({"path": str(wp), "ok": False, "dur_s": 0.0, "rms": 0.0})

    del llm, codec
    torch.cuda.empty_cache()

    proc = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0", torch_dtype=torch.float16).to(args.device).eval()
    scored = []
    for i, (lang, vname, text) in enumerate(UTTERANCES):
        for sname, rec in (("original_fp32", orig_wavs[i]), ("harmony_q8_c11", harm_wavs[i])):
            hyp = ""
            if rec["ok"]:
                a, sr = sf.read(rec["path"], dtype="float32")
                if sr != 16000:
                    a = librosa.resample(a, orig_sr=sr, target_sr=16000)
                inp = proc.apply_transcription_request(a, language="ar" if lang.startswith("ar") else "en").to(args.device, dtype=torch.float16)
                with torch.no_grad():
                    out = asr.generate(**inp, max_new_tokens=256)
                hyp = proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0].strip()
            scored.append({"idx": i, "sys": sname, "lang": lang, "voice": vname, "ref": text, "asr_hyp": hyp, **rec})

    summary = {}
    for sname in ("original_fp32", "harmony_q8_c11"):
        summary[sname] = {}
        for grp in ("en", "ar_msa", "ar_gulf", "ar_all", "all"):
            sub = [x for x in scored if x["sys"] == sname and (grp == "all" or (grp == "ar_all" and x["lang"].startswith("ar")) or x["lang"] == grp)]
            rn = [norm_text(x["ref"], x["lang"]) for x in sub]
            hn = [norm_text(x["asr_hyp"], x["lang"]) for x in sub]
            summary[sname][grp] = {
                "n": len(sub),
                "wer_norm_pct": round(jiwer.wer(rn, hn) * 100.0, 3),
                "cer_norm_pct": round(jiwer.cer(rn, hn) * 100.0, 3),
                "mean_dur_s": round(float(np.mean([x["dur_s"] for x in sub])), 2),
                "mean_rms": round(float(np.mean([x["rms"] for x in sub])), 4),
            }
    Path(args.out).write_text(json.dumps({"summary": summary, "utterances": scored}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
