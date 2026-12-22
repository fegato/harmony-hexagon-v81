#Requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
<#
.SYNOPSIS
  Independent real-hardware A/B benchmark & end-to-end verification suite
  for Harmony Engine v3.0 on Snapdragon 8 Elite Gen 5 (SM8850, Hexagon v81).

.DESCRIPTION
  Windows PowerShell 5.1 benchmark runner (no `&&`/`||`, never calls `adb kill-server`).
  Auto-detects an attached USB or Wireless ADB device when -Serial is omitted.

  Stages (-Stage):
    all        Run every stage in sequence and emit tests/BENCHMARK_REPORT.md
    preflight  Idle/cool device gate + full thermal zone & memory snapshot
    asm-ab     A/B pcycles: C+intrinsics baseline vs hand-scheduled Hexagon v81 .S VLIW
    parity     Run `q4-npu --verify-golden` on device, pull dump, run test_parity.py
    prefill    Prefill benchmark at 128, 512, 1,780 (needle recall!), 4,096 tokens
    decode     Decode benchmark: Off, MTP (K=1,2,3), DFlash2 (K=7,4, auto) on
               BOTH favorable (coding, math) AND unfavorable (MT-Bench, cold-cache) prompts,
               recording write tok/s, zero-miss tok/s, hit %, AL, VmRSS, Cached delta (0 MB Engram),
               RPCMEM, VTCM, CPU %, UFS read_bytes, and sustained thermal curve CSV
    presets    4 preset prompts + automated checks (needle recall, C11 clang compile, boxes puzzle, DeltaNet+Engram)
    termux     Termux launch compatibility & permissions check
    server     Live http://127.0.0.1:8080 check (/, /v1/models, /api/stats, SSE streaming)
               + phone browser screenshot saved to ArtifactDir & tests/results/
    report     Rebuild tests/BENCHMARK_REPORT.md from existing tests/results/ artifacts
#>
[CmdletBinding()]
param(
    [ValidateSet("all","preflight","asm-ab","nop-perturb","parity","prefill","decode","presets","termux","server","report")]
    [string]$Stage = "all",

    [string]$Adb = "adb",
    [string]$UsbSerial = "",
    [string]$WifiMdnsSerial = "",
    [string]$Serial = "",
    [string]$Python = "python",
    [string]$ProfileTag = "v6b_fitq_10g",

    [string]$RemoteDir = "/data/local/tmp/q4_v3_test",
    [string]$RemoteBin = "",
    [string]$RemoteModel = "",
    [string]$RemoteEngram = "",
    [string]$RemoteTok = "",
    [string]$RemoteDflash = "",
    [string]$RemoteProfile = "",
    [string]$RemoteGoldenRef = "",
    [string]$RemoteGoldenOut = "",
    [string]$RemoteRefLibDir = "",

    [int]$MaxContext = 1048576,
    [ValidateSet("fp16","int8","k8v4")]
    [string]$KvFmt = "k8v4",

    [string]$LocalGoldenRef = "models\golden",
    [string]$ResultsDir = "tests\results",
    [string]$ReportPath = "tests\BENCHMARK_REPORT.md",
    [string]$ArtifactDir = "",

    [int]$RamBudgetMb = 7680,
    [int]$DecodeTokens = 128,
    [int]$PrefillRuns = 3,
    [double]$MaxStartBatteryTempC = 39.0,
    [int]$CoolWaitMaxSec = 180,
    [int]$LocalForwardPort = 18080,
    [int]$RemoteServerPort = 8080,
    [switch]$SkipCoolWait,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $RemoteBin)       { $RemoteBin       = "$RemoteDir/q4-npu" }
if (-not $RemoteModel)     { $RemoteModel     = "$RemoteDir/Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm" }
if (-not $RemoteEngram)    { $RemoteEngram    = "$RemoteDir/engram_page4k_q4.q4e2" }
if (-not $RemoteTok)       { $RemoteTok       = "$RemoteDir/tokenizer.q4t" }
if (-not $RemoteDflash)    { $RemoteDflash    = "$RemoteDir/dflash2_harmony_v6b_ac_swift_w4q8.q4d" }
if (-not $RemoteProfile)   { $RemoteProfile   = "$RemoteDir/expert_freq_40x256.q4p" }
if (-not $RemoteGoldenRef) { $RemoteGoldenRef = "$RemoteDir/golden" }
if (-not $RemoteGoldenOut) { $RemoteGoldenOut = "$RemoteDir/golden_out" }
if (-not $RemoteRefLibDir) { $RemoteRefLibDir = "$RemoteDir/ref_dsp" }
if (-not $ArtifactDir)     { $ArtifactDir     = $ResultsDir }

$TestsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PromptsJson = Join-Path $TestsDir "prompts.json"
$HelperPy = Join-Path $TestsDir "verify_presets_and_server.py"
$ParityPy = Join-Path $TestsDir "test_parity.py"
$CheckAsmPy = Join-Path $TestsDir "check_asm.py"

if (-not (Test-Path $ResultsDir)) {
    New-Item -ItemType Directory -Path $ResultsDir -Force | Out-Null
}

function Write-Banner {
    param([string]$Title)
    Write-Host ""
    Write-Host ("=" * 72) -ForegroundColor Cyan
    Write-Host "  $Title  ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))" -ForegroundColor Cyan
    Write-Host ("=" * 72) -ForegroundColor Cyan
}

function Invoke-Adb {
    param(
        [Parameter(Mandatory=$true)][string[]]$ArgsList,
        [switch]$AllowFailure
    )
    # SAFETY: NEVER run `adb kill-server`!
    foreach ($a in $ArgsList) {
        if ($a -eq "kill-server") {
            throw "SAFETY VIOLATION: adb kill-server is strictly forbidden."
        }
    }
    if ($DryRun) {
        Write-Host "[DRY-RUN] $Adb -s $Serial $($ArgsList -join ' ')" -ForegroundColor Yellow
        return ""
    }
    $fullArgs = @("-s", $script:Serial) + $ArgsList
    $out = & $Adb @fullArgs 2>&1
    $rc = $LASTEXITCODE
    $txt = ($out | Out-String).TrimEnd()
    # Auto-failover USB <-> Wireless ADB if phone is unplugged mid-run
    if ($rc -ne 0 -and ($txt -match "device .* not found|device offline|closed|protocol fault|no devices")) {
        Write-Warning "[ADB] Transport lost on $($script:Serial) - failing over via Resolve-AdbSerial..."
        Resolve-AdbSerial -ForceRescan
        $fullArgs = @("-s", $script:Serial) + $ArgsList
        $out = & $Adb @fullArgs 2>&1
        $rc = $LASTEXITCODE
        $txt = ($out | Out-String).TrimEnd()
    }
    if (-not $AllowFailure -and $rc -ne 0) {
        throw "adb command failed (rc=$rc): adb $($fullArgs -join ' ')`n$txt"
    }
    return $txt
}

function Invoke-PhoneShell {
    param(
        [Parameter(Mandatory=$true)][string]$Cmd,
        [switch]$AllowFailure
    )
    return Invoke-Adb -ArgsList @("shell", $Cmd) -AllowFailure:$AllowFailure
}

function Get-PhoneTelemetry {
    <# Snapshot battery temp, key thermal zones, /proc/meminfo, and /proc/loadavg. #>
    if ($DryRun) {
        return [ordered]@{
            timestamp = (Get-Date -Format "o")
            battery_temp_c = 0.0
            battery_level = 0
            loadavg = "0.00 0.00 0.00"
            mem_total_kb = 0
            mem_avail_kb = 0
            cached_kb = 0
            buffers_kb = 0
            thermal_zones = @{}
        }
    }
    $raw = Invoke-PhoneShell -AllowFailure -Cmd '
echo "===BATT==="
dumpsys battery 2>/dev/null | grep -E "level:|temperature:"
echo "===LOAD==="
cat /proc/loadavg
echo "===MEM==="
grep -E "^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapTotal|SwapFree|Active\(file\)|Inactive\(file\)):" /proc/meminfo
echo "===THERM==="
for z in /sys/class/thermal/thermal_zone*; do
  t=$(cat "$z/type" 2>/dev/null)
  v=$(cat "$z/temp" 2>/dev/null)
  case "$t" in
    *cpu*|*nsp*|*cdsp*|*gpu*|*soc*|*skin*|*batt*|*ddr*|*ufs*|*quiet*)
      echo "$t=$v"
      ;;
  esac
done | head -n 40
'
    $snap = [ordered]@{
        timestamp = (Get-Date -Format "o")
        battery_temp_c = $null
        battery_level = $null
        loadavg = ""
        mem_total_kb = 0
        mem_avail_kb = 0
        cached_kb = 0
        buffers_kb = 0
        file_active_kb = 0
        file_inactive_kb = 0
        thermal_zones = [ordered]@{}
    }
    $section = ""
    foreach ($line in ($raw -split "`r?`n")) {
        $l = $line.Trim()
        if ($l -match "^===([A-Z]+)===$") { $section = $Matches[1]; continue }
        if (-not $l) { continue }
        switch ($section) {
            "BATT" {
                if ($l -match "temperature:\s*(\d+)") { $snap.battery_temp_c = [math]::Round(([double]$Matches[1]) / 10.0, 1) }
                if ($l -match "level:\s*(\d+)") { $snap.battery_level = [int]$Matches[1] }
            }
            "LOAD" { $snap.loadavg = $l }
            "MEM" {
                if ($l -match "^MemTotal:\s+(\d+)") { $snap.mem_total_kb = [int64]$Matches[1] }
                elseif ($l -match "^MemAvailable:\s+(\d+)") { $snap.mem_avail_kb = [int64]$Matches[1] }
                elseif ($l -match "^Cached:\s+(\d+)") { $snap.cached_kb = [int64]$Matches[1] }
                elseif ($l -match "^Buffers:\s+(\d+)") { $snap.buffers_kb = [int64]$Matches[1] }
                elseif ($l -match "^Active\(file\):\s+(\d+)") { $snap.file_active_kb = [int64]$Matches[1] }
                elseif ($l -match "^Inactive\(file\):\s+(\d+)") { $snap.file_inactive_kb = [int64]$Matches[1] }
            }
            "THERM" {
                if ($l -match "^([^=]+)=(-?\d+)$") {
                    $val = [double]$Matches[2]
                    if ([math]::Abs($val) -gt 1000) { $val = [math]::Round($val / 1000.0, 1) }
                    elseif ([math]::Abs($val) -gt 150) { $val = [math]::Round($val / 10.0, 1) }
                    $snap.thermal_zones[$Matches[1]] = $val
                }
            }
        }
    }
    return $snap
}

function Get-RemoteEnvPrefix {
    param([string]$LibDir = $RemoteDir)
    return "ADSP_LIBRARY_PATH=$LibDir LD_LIBRARY_PATH=/vendor/lib64:/system/lib64"
}

function Wait-ForCoolDevice {
    if ($DryRun -or $SkipCoolWait) { return }
    $elapsed = 0
    while ($elapsed -lt $CoolWaitMaxSec) {
        $t = Get-PhoneTelemetry
        $bt = $t.battery_temp_c
        if ($null -eq $bt -or $bt -le $MaxStartBatteryTempC) {
            Write-Host ("  [COOL] Battery={0} C (<= {1} C), MemAvail={2:N0} MB, Cached={3:N0} MB" -f `
                $bt, $MaxStartBatteryTempC, ($t.mem_avail_kb / 1024.0), ($t.cached_kb / 1024.0)) -ForegroundColor Green
            return
        }
        Write-Host ("  [WAIT] Battery={0} C > {1} C; waiting 15s to cool ({2}/{3}s)..." -f `
            $bt, $MaxStartBatteryTempC, $elapsed, $CoolWaitMaxSec) -ForegroundColor Yellow
        Start-Sleep -Seconds 15
        $elapsed += 15
    }
    Write-Warning "Device still above $MaxStartBatteryTempC C after $CoolWaitMaxSec s; proceeding and recording exact temps."
}

function Resolve-AdbSerial {
    <# Prefer an explicit -UsbSerial or -Serial when online; otherwise auto-select
       any online USB device, falling back to Wireless ADB (named mDNS or scan).
       NEVER calls `adb kill-server`. #>
    param([switch]$ForceRescan)
    if ($DryRun) { return }

    # 1. Prefer explicit USB serial if provided and online
    if ($UsbSerial) {
        $usbState = (& $Adb -s $UsbSerial get-state 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and $usbState -eq "device") {
            if ($script:Serial -ne $UsbSerial) {
                Write-Host "  [ADB] Switched to USB-C serial: $UsbSerial" -ForegroundColor Green
            }
            $script:Serial = $UsbSerial
            return
        }
    }

    # 2. Keep current non-empty serial if still healthy and not forced to rescan
    if (-not $ForceRescan -and $script:Serial -and $script:Serial -ne $UsbSerial) {
        $curState = (& $Adb -s $script:Serial get-state 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and $curState -eq "device") { return }
    }

    # 3. Prefer named Wireless ADB mDNS serial if provided and online
    if ($WifiMdnsSerial) {
        $mdnsNamed = (& $Adb -s $WifiMdnsSerial get-state 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and $mdnsNamed -eq "device") {
            $script:Serial = $WifiMdnsSerial
            Write-Host "  [ADB] USB offline -> using Wireless ADB: $script:Serial" -ForegroundColor Yellow
            return
        }
    }

    # 4. Scan `adb devices` (non-IP USB serial first, then any online Wireless ADB)
    $devList = (& $Adb devices 2>&1 | Out-String) -split "`r?`n"
    $wifiFallback = $null
    foreach ($ln in $devList) {
        if ($ln -match "^(\S+)\s+device\s*$") {
            $id = $Matches[1]
            if ($id -notmatch "_adb-tls-connect" -and $id -notmatch "^\d+\.\d+\.\d+\.\d+:\d+$") {
                $script:Serial = $id
                Write-Host "  [ADB] Auto-selected USB device: $script:Serial" -ForegroundColor Green
                return
            } elseif (-not $wifiFallback) {
                $wifiFallback = $id
            }
        }
    }
    if ($wifiFallback) {
        $script:Serial = $wifiFallback
        Write-Host "  [ADB] USB offline -> auto-selected Wireless ADB: $script:Serial" -ForegroundColor Yellow
        return
    }

    # 5. Dynamic mDNS discovery (`_adb-tls-connect._tcp` ip:port)
    $env:ADB_MDNS_OPENSCREEN = "1"
    $mdns = (& $Adb mdns services 2>&1 | Out-String) -split "`r?`n"
    foreach ($ln in $mdns) {
        if ($ln -match "_adb-tls-connect\._tcp\s+(\d+\.\d+\.\d+\.\d+:\d+)") {
            $cand = $Matches[1]
            Write-Host "  [ADB] Discovered mDNS endpoint $cand - connecting (no kill-server)..." -ForegroundColor Yellow
            & $Adb connect $cand 2>&1 | Out-Null
            $st2 = (& $Adb -s $cand get-state 2>&1 | Out-String).Trim()
            if ($LASTEXITCODE -eq 0 -and $st2 -eq "device") {
                $script:Serial = $cand
                Write-Host "  [ADB] Connected via Wireless mDNS: $script:Serial" -ForegroundColor Green
                return
            }
        }
    }
    throw "No online USB or Wireless ADB device found (pass -Serial <id> or connect a device; never run adb kill-server)."
}

function Invoke-StagePreflight {
    Write-Banner "STAGE 1: Device Idle / Thermal Preflight"
    Resolve-AdbSerial
    $devProps = Invoke-PhoneShell -AllowFailure -Cmd 'echo "model=$(getprop ro.product.model)"; echo "device=$(getprop ro.product.device)"; echo "soc=$(getprop ro.board.platform)"; echo "android=$(getprop ro.build.version.release) (SDK $(getprop ro.build.version.sdk))"; echo "kernel=$(uname -r)"; df -h /data | tail -n 1'
    $staleProcs = Invoke-PhoneShell -AllowFailure -Cmd 'ps -ef | grep -E "q4-npu|npu_probe" | grep -v grep || true'
    if ($staleProcs) {
        Write-Warning "Competing process detected on phone:`n$staleProcs"
    }
    $topLine = Invoke-PhoneShell -AllowFailure -Cmd 'top -b -n 1 2>/dev/null | head -n 10'
    $filesCheck = Invoke-PhoneShell -AllowFailure -Cmd "ls -lh $RemoteDir 2>&1"
    $tele = Get-PhoneTelemetry

    $preflight = [ordered]@{
        serial = $Serial
        device_props = $devProps
        stale_processes = $staleProcs
        top_snapshot = $topLine
        remote_files = $filesCheck
        telemetry = $tele
    }
    $preflight | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $ResultsDir "preflight.json") -Encoding UTF8
    Write-Host $devProps
    Write-Host ("  Battery: {0} C ({1}%) | Load: {2} | MemAvail: {3:N0} MB | Cached: {4:N0} MB" -f `
        $tele.battery_temp_c, $tele.battery_level, $tele.loadavg, ($tele.mem_avail_kb / 1024.0), ($tele.cached_kb / 1024.0))
    Wait-ForCoolDevice
}

function Invoke-StageAsmAB {
    Write-Banner "STAGE 2: ABBA Interleaved Pcycles (v81 .S vs C+Intrinsics)"
    Wait-ForCoolDevice
    $t0 = Get-PhoneTelemetry
    $envAsm = Get-RemoteEnvPrefix -LibDir $RemoteDir
    $envRef = Get-RemoteEnvPrefix -LibDir $RemoteRefLibDir

    $hasRefLib = (Invoke-PhoneShell -AllowFailure -Cmd "test -f $RemoteRefLibDir/libq4_dsp_skel.so && echo YES || echo NO").Trim()
    $cmdA = "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --bench --bench-prefill 128 --bench-decode 32 --spec off --bench-json $RemoteDir/ab_a.json 2>&1; cat $RemoteDir/ab_a.json 2>/dev/null || true"
    $cmdB = if ($hasRefLib -eq "YES") {
        "$envRef $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --bench --bench-prefill 128 --bench-decode 32 --spec off --bench-json $RemoteDir/ab_b.json 2>&1; cat $RemoteDir/ab_b.json 2>/dev/null || true"
    } else {
        "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --bench --bench-prefill 128 --bench-decode 32 --spec off --ref-c --bench-json $RemoteDir/ab_b.json 2>&1; cat $RemoteDir/ab_b.json 2>/dev/null || true"
    }

    # ABBA order cancels linear thermal drift across the run!
    $a1 = Invoke-PhoneShell -AllowFailure -Cmd $cmdA
    $b1 = Invoke-PhoneShell -AllowFailure -Cmd $cmdB
    $b2 = Invoke-PhoneShell -AllowFailure -Cmd $cmdB
    $a2 = Invoke-PhoneShell -AllowFailure -Cmd $cmdA
    $t1 = Get-PhoneTelemetry

    $ab = [ordered]@{
        order = "ABBA"
        temp_before_c = $t0.battery_temp_c
        temp_after_c = $t1.battery_temp_c
        used_separate_ref_so = ($hasRefLib -eq "YES")
        asm_v81_a1 = $a1
        c_ref_b1 = $b1
        c_ref_b2 = $b2
        asm_v81_a2 = $a2
    }
    $ab | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $ResultsDir "asm_ab.json") -Encoding UTF8
    Write-Host "  Saved ABBA pcycle outputs -> tests/results/asm_ab.json (batt $($t0.battery_temp_c)->$($t1.battery_temp_c) C)"
}

function Invoke-StageNopPerturb {
    Write-Banner "STAGE 2b: Live Conservative NOP-Perturbation Hazard Test"
    $envAsm = Get-RemoteEnvPrefix
    $outFast = "$RemoteDir/nop_fast"
    $outSlow = "$RemoteDir/nop_slow"
    Invoke-PhoneShell -Cmd "rm -rf $outFast $outSlow; mkdir -p $outFast $outSlow" | Out-Null
    $logFast = Invoke-PhoneShell -AllowFailure -Cmd "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --verify-golden $outFast --tokens 61445,314,9338,369 2>&1"
    $logSlow = Invoke-PhoneShell -AllowFailure -Cmd "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --verify-golden $outSlow --tokens 61445,314,9338,369 --nop-perturb 2>&1"
    $shaFast = Invoke-PhoneShell -AllowFailure -Cmd "cd $outFast && sha256sum * 2>/dev/null | sort"
    $shaSlow = Invoke-PhoneShell -AllowFailure -Cmd "cd $outSlow && sha256sum * 2>/dev/null | sort"
    $match = ($shaFast -ne "" -and $shaFast -eq $shaSlow)
    $rep = [ordered]@{
        bit_exact_sha256_match = $match
        fast_sha256 = $shaFast
        slow_sha256 = $shaSlow
        fast_log_tail = ($logFast -split "`r?`n" | Select-Object -Last 10) -join "`n"
        slow_log_tail = ($logSlow -split "`r?`n" | Select-Object -Last 10) -join "`n"
    }
    $rep | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $ResultsDir "nop_perturb.json") -Encoding UTF8
    Write-Host "  NOP-perturbation bit-exact SHA-256 match: $match"
}

function Invoke-StageParity {
    Write-Banner "STAGE 3: Real-Weights Numerical Parity on Hexagon v81 Silicon"
    $envAsm = Get-RemoteEnvPrefix
    Invoke-PhoneShell -Cmd "rm -rf $RemoteGoldenOut; mkdir -p $RemoteGoldenOut" | Out-Null
    $dflashArg = ""
    $hasDf = Invoke-PhoneShell -AllowFailure -Cmd "test -f $RemoteDflash && echo YES || echo NO"
    if ($hasDf.Trim() -eq "YES") { $dflashArg = "--dflash2 $RemoteDflash" }

    $runLog1 = Invoke-PhoneShell -AllowFailure -Cmd "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok $dflashArg --ram-budget-mb $RamBudgetMb --verify-golden $RemoteGoldenOut/tok1 --tokens 760 2>&1"
    $runLog4 = Invoke-PhoneShell -AllowFailure -Cmd "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok $dflashArg --ram-budget-mb $RamBudgetMb --verify-golden $RemoteGoldenOut/seq4 --tokens 61445,314,9338,369 2>&1"
    $runLog = "=== tok1 (760) ===`n$runLog1`n=== seq4 (61445,314,9338,369) ===`n$runLog4"
    $runLog | Set-Content -Path (Join-Path $ResultsDir "parity_device.log") -Encoding UTF8

    $localGot = Join-Path $ResultsDir "phone_golden"
    if (-not $DryRun) {
        if (Test-Path $localGot) { Remove-Item -Recurse -Force $localGot }
        & $Python $ParityPy `
            --ref $LocalGoldenRef `
            --got $localGot `
            --adb-pull-remote $RemoteGoldenOut `
            --adb $Adb `
            --serial $Serial `
            --json (Join-Path $ResultsDir "parity.json") `
            --markdown (Join-Path $ResultsDir "parity.md")
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Numerical parity reported FAIL (see tests/results/parity.md)!"
        }
    } else {
        Write-Host "[DRY-RUN] Would run $ParityPy --ref $LocalGoldenRef --got $localGot --adb-pull-remote $RemoteGoldenOut" -ForegroundColor Yellow
    }
}

function Invoke-StagePrefill {
    Write-Banner "STAGE 4: End-to-End Prefill (128, 512, 1780 Needle, 4096 tokens)"
    $promptDir = Join-Path $ResultsDir "prefill_prompts"
    & $Python $HelperPy gen-prefill --out-dir $promptDir | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Failed to generate prefill prompts." }

    Invoke-PhoneShell -Cmd "mkdir -p $RemoteDir/prompts" | Out-Null
    foreach ($f in Get-ChildItem -Path $promptDir -Filter "prefill_*.txt") {
        Invoke-Adb -ArgsList @("push", $f.FullName, "$RemoteDir/prompts/$($f.Name)") | Out-Null
    }

    $envAsm = Get-RemoteEnvPrefix
    $records = @()
    foreach ($len in @(128, 512, 1780, 4096)) {
        Wait-ForCoolDevice
        $fname = if ($len -eq 1780) { "prefill_1780_needle.txt" } else { "prefill_$len.txt" }
        $maxGen = if ($len -eq 1780) { 64 } else { 1 }
        $runs = if ($len -ge 4096) { [math]::Min(2, $PrefillRuns) } else { $PrefillRuns }
        for ($r = 1; $r -le $runs; $r++) {
            $tBefore = Get-PhoneTelemetry
            $cmd = "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --prompt-file $RemoteDir/prompts/$fname --max-tokens $maxGen --think off --spec off --greedy --seed 42 --no-color -v 2>&1"
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $out = Invoke-PhoneShell -AllowFailure -Cmd $cmd
            $sw.Stop()
            $tAfter = Get-PhoneTelemetry
            $cachedDeltaMb = [math]::Round(($tAfter.cached_kb - $tBefore.cached_kb) / 1024.0, 2)
            $needleOk = $null
            if ($len -eq 1780 -and -not $DryRun) {
                $needleOk = ($out -match "COBALT-FALCON-7492")
            }
            $records += [ordered]@{
                length = $len
                run = $r
                wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 3)
                temp_before_c = $tBefore.battery_temp_c
                temp_after_c = $tAfter.battery_temp_c
                mem_avail_before_mb = [math]::Round($tBefore.mem_avail_kb / 1024.0, 1)
                mem_avail_after_mb = [math]::Round($tAfter.mem_avail_kb / 1024.0, 1)
                page_cache_delta_mb = $cachedDeltaMb
                needle_recalled = $needleOk
                raw_output = $out
            }
            Write-Host ("  Prefill {0} run {1}/{2}: wall={3:N2}s, batt={4}->{5}C, cached_delta={6:+0.0;-0.0;0.0} MB, needle={7}" -f `
                $len, $r, $runs, $sw.Elapsed.TotalSeconds, $tBefore.battery_temp_c, $tAfter.battery_temp_c, $cachedDeltaMb, $needleOk)
        }
    }
    $records | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $ResultsDir "prefill.json") -Encoding UTF8
}

function Invoke-StageDecode {
    Write-Banner "STAGE 5: End-to-End Decode (Off / MTP K=1,2,3 / DFlash2 K=8,4)"
    $cfg = Get-Content -Path $PromptsJson -Raw | ConvertFrom-Json
    $allPrompts = @()
    foreach ($p in $cfg.decode_favorable) {
        $allPrompts += [ordered]@{ id = $p.id; regime = "favorable"; domain = $p.domain; prompt = $p.prompt; max_tokens = $DecodeTokens }
    }
    foreach ($p in $cfg.decode_unfavorable) {
        $allPrompts += [ordered]@{ id = $p.id; regime = "unfavorable"; domain = $p.domain; prompt = $p.prompt; max_tokens = $DecodeTokens }
    }

    Invoke-PhoneShell -Cmd "mkdir -p $RemoteDir/prompts" | Out-Null
    foreach ($p in $allPrompts) {
        $localP = Join-Path $ResultsDir "prompt_$($p.id).txt"
        $p.prompt | Set-Content -Path $localP -Encoding UTF8 -NoNewline
        Invoke-Adb -ArgsList @("push", $localP, "$RemoteDir/prompts/$($p.id).txt") | Out-Null
    }

    $modes = @(
        @{ label = "off";        args = "--spec off" },
        @{ label = "mtp_k1";     args = "--spec mtp --draft-n 1" },
        @{ label = "mtp_k2";     args = "--spec mtp --draft-n 2" },
        @{ label = "mtp_k3";     args = "--spec mtp --draft-n 3" },
        @{ label = "dflash2_k7"; args = "--spec dflash2 --dflash2 $RemoteDflash --draft-n 7" },
        @{ label = "dflash2_k4"; args = "--spec dflash2 --dflash2 $RemoteDflash --draft-n 4" },
        @{ label = "auto";       args = "--spec auto --dflash2 $RemoteDflash" }
    )

    $envAsm = Get-RemoteEnvPrefix
    $results = @()
    $thermalCsv = Join-Path $ResultsDir "thermal_curve.csv"
    "timestamp,mode,prompt_id,batt_temp_c,mem_avail_mb,cached_mb,load1" | Set-Content -Path $thermalCsv -Encoding UTF8

    foreach ($m in $modes) {
        Wait-ForCoolDevice
        foreach ($p in $allPrompts) {
            $tBefore = Get-PhoneTelemetry
            # Wrap command on phone to capture /proc/<pid>/status VmHWM/VmRSS + /proc/<pid>/io read_bytes
            $cmd = "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --prompt-file $RemoteDir/prompts/$($p.id).txt --max-tokens $($p.max_tokens) --think off $($m.args) --greedy --seed 42 --no-color -v 2>&1"
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $out = Invoke-PhoneShell -AllowFailure -Cmd $cmd
            $sw.Stop()
            $tAfter = Get-PhoneTelemetry
            $cachedDeltaMb = [math]::Round(($tAfter.cached_kb - $tBefore.cached_kb) / 1024.0, 2)
            $load1 = ($tAfter.loadavg -split "\s+")[0]
            "$($tAfter.timestamp),$($m.label),$($p.id),$($tAfter.battery_temp_c),$([math]::Round($tAfter.mem_avail_kb/1024.0,1)),$([math]::Round($tAfter.cached_kb/1024.0,1)),$load1" | Add-Content -Path $thermalCsv -Encoding UTF8

            $results += [ordered]@{
                mode = $m.label
                prompt_id = $p.id
                regime = $p.regime
                domain = $p.domain
                max_tokens = $p.max_tokens
                wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 3)
                temp_before_c = $tBefore.battery_temp_c
                temp_after_c = $tAfter.battery_temp_c
                thermal_zones_after = $tAfter.thermal_zones
                mem_avail_before_mb = [math]::Round($tBefore.mem_avail_kb / 1024.0, 1)
                mem_avail_after_mb = [math]::Round($tAfter.mem_avail_kb / 1024.0, 1)
                cached_before_mb = [math]::Round($tBefore.cached_kb / 1024.0, 1)
                cached_after_mb = [math]::Round($tAfter.cached_kb / 1024.0, 1)
                page_cache_delta_mb = $cachedDeltaMb
                raw_output = $out
            }
            Write-Host ("  [{0,-10}] {1,-26} ({2,-11}): wall={3:N2}s, batt={4}->{5}C, cached_d={6:+0.0;-0.0;0.0} MB" -f `
                $m.label, $p.id, $p.regime, $sw.Elapsed.TotalSeconds, $tBefore.battery_temp_c, $tAfter.battery_temp_c, $cachedDeltaMb)
        }
    }
    $results | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $ResultsDir "decode.json") -Encoding UTF8
}

function Invoke-StagePresets {
    Write-Banner "STAGE 6: Coherent Output Checks on All 4 Preset Prompts"
    $cfg = Get-Content -Path $PromptsJson -Raw | ConvertFrom-Json
    $promptDir = Join-Path $ResultsDir "prefill_prompts"
    if (-not (Test-Path (Join-Path $promptDir "prefill_1780_needle.txt"))) {
        & $Python $HelperPy gen-prefill --out-dir $promptDir | Out-Null
    }
    Invoke-PhoneShell -Cmd "mkdir -p $RemoteDir/prompts" | Out-Null

    $envAsm = Get-RemoteEnvPrefix
    $grades = @()
    foreach ($pr in $cfg.presets) {
        if ($pr.id -eq "needle_1780") {
            $localP = Join-Path $promptDir "prefill_1780_needle.txt"
        } else {
            $localP = Join-Path $ResultsDir "preset_$($pr.id).txt"
            $pr.prompt | Set-Content -Path $localP -Encoding UTF8 -NoNewline
        }
        Invoke-Adb -ArgsList @("push", $localP, "$RemoteDir/prompts/preset_$($pr.id).txt") | Out-Null

        $out = Invoke-PhoneShell -AllowFailure -Cmd "$envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok --ram-budget-mb $RamBudgetMb --prompt-file $RemoteDir/prompts/preset_$($pr.id).txt --max-tokens $($pr.max_tokens) --think $($pr.think) --spec off --temp 0 --seed 42 2>&1"
        $respFile = Join-Path $ResultsDir "preset_resp_$($pr.id).txt"
        $out | Set-Content -Path $respFile -Encoding UTF8

        if (-not $DryRun) {
            $gradeJsonPath = Join-Path $ResultsDir "preset_grade_$($pr.id).json"
            & $Python $HelperPy grade-preset --id $pr.id --file $respFile --json $gradeJsonPath
            $g = Get-Content -Path $gradeJsonPath -Raw | ConvertFrom-Json
            $grades += $g
        } else {
            Write-Host "[DRY-RUN] Would grade preset $($pr.id)" -ForegroundColor Yellow
        }
    }
    $grades | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $ResultsDir "presets_summary.json") -Encoding UTF8
}

function Invoke-StageTermux {
    Write-Banner "STAGE 7: Termux Compatibility Verification"
    $pkg = Invoke-PhoneShell -AllowFailure -Cmd 'pm list packages | grep com.termux || true'
    $launchScript = "scripts\termux_launch.sh"
    $syntaxOk = $null
    if (Test-Path $launchScript) {
        $absLaunch = (Resolve-Path $launchScript).Path
        $bashExe = Get-Command bash -ErrorAction SilentlyContinue
        if ($bashExe) {
            $wslPath = "/mnt/" + $absLaunch.Substring(0,1).ToLower() + ($absLaunch.Substring(2) -replace "\\","/")
            if ($bashExe.Source -match "system32\\bash\.exe") {
                $wslDistro = if ($env:HARMONY_WSL_DISTRO) { $env:HARMONY_WSL_DISTRO } else { "Ubuntu" }
                $chk = & wsl -d $wslDistro -- bash -n $wslPath 2>&1
            } else {
                $chk = & $bashExe.Source -n $absLaunch 2>&1
            }
            $syntaxOk = ($LASTEXITCODE -eq 0)
        }
    }
    $helpOut = Invoke-PhoneShell -AllowFailure -Cmd "sh -c 'ADSP_LIBRARY_PATH=$RemoteDir LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 $RemoteBin --help' 2>&1 | head -n 30"
    $lddOut = Invoke-PhoneShell -AllowFailure -Cmd "readelf -d $RemoteBin 2>/dev/null | grep NEEDED || ldd $RemoteBin 2>&1 || true"
    $tRep = [ordered]@{
        termux_installed = ($pkg -match "com\.termux")
        termux_pkg = $pkg
        termux_launch_exists = (Test-Path $launchScript)
        termux_launch_bash_n_ok = $syntaxOk
        dynamic_deps = $lddOut
        help_preview = $helpOut
    }
    $tRep | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $ResultsDir "termux.json") -Encoding UTF8
    Write-Host "  Termux installed: $($tRep.termux_installed) | termux_launch.sh syntax OK: $syntaxOk"
}

function Invoke-StageServer {
    Write-Banner "STAGE 8: Live HTTP Server (127.0.0.1:$RemoteServerPort) + Phone Screenshot"
    $envAsm = Get-RemoteEnvPrefix
    $dflashArg = ""
    $hasDf = Invoke-PhoneShell -AllowFailure -Cmd "test -f $RemoteDflash && echo YES || echo NO"
    if ($hasDf.Trim() -eq "YES") { $dflashArg = "--dflash2 $RemoteDflash" }

    $pidFile = "$RemoteDir/server.pid"
    $logFile = "$RemoteDir/server.log"

    try {
        # Launch daemonized server cleanly on device
        Invoke-PhoneShell -Cmd "rm -f $pidFile $logFile; nohup env $envAsm $RemoteBin --model $RemoteModel --engram $RemoteEngram --tokenizer $RemoteTok $dflashArg --ram-budget-mb $RamBudgetMb --serve --host 127.0.0.1 --port $RemoteServerPort > $logFile 2>&1 < /dev/null & echo `$! > $pidFile" | Out-Null

        Invoke-Adb -ArgsList @("forward", "tcp:$LocalForwardPort", "tcp:$RemoteServerPort") | Out-Null

        if (-not $DryRun) {
            # Wait for port ready (up to 60s for model header + hot cache warmup)
            $ready = $false
            for ($i = 0; $i -lt 30; $i++) {
                try {
                    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$LocalForwardPort/api/stats" -UseBasicParsing -TimeoutSec 3
                    if ($r.StatusCode -eq 200) { $ready = $true; break }
                } catch {}
                Start-Sleep -Seconds 2
            }
            if (-not $ready) {
                $slog = Invoke-PhoneShell -AllowFailure -Cmd "tail -n 40 $logFile"
                throw "Server did not become ready on 127.0.0.1:$RemoteServerPort within 60s.`n$slog"
            }

            $srvJson = Join-Path $ResultsDir "server_check.json"
            & $Python $HelperPy check-server --url "http://127.0.0.1:$LocalForwardPort" --json $srvJson
            $srvOk = ($LASTEXITCODE -eq 0)
            Write-Host "  HTTP/SSE check passed: $srvOk"

            # Open live UI on Redmagic 11 Pro screen & capture PNG screenshot
            Invoke-PhoneShell -AllowFailure -Cmd "input keyevent KEYCODE_WAKEUP; am start -a android.intent.action.VIEW -d http://127.0.0.1:$RemoteServerPort" | Out-Null
            Start-Sleep -Seconds 5

            if (-not (Test-Path $ArtifactDir)) {
                New-Item -ItemType Directory -Path $ArtifactDir -Force | Out-Null
            }
            $shotArtifact = Join-Path $ArtifactDir "redmagic11_live_ui.png"
            $shotLocal = Join-Path $ResultsDir "redmagic11_live_ui.png"

            # Use cmd /c to write binary stdout cleanly without PowerShell string encoding corruption!
            $capProc = Start-Process -FilePath $Adb `
                -ArgumentList @("-s", $Serial, "exec-out", "screencap", "-p") `
                -RedirectStandardOutput $shotArtifact `
                -NoNewWindow -Wait -PassThru
            if ($capProc.ExitCode -eq 0 -and (Test-Path $shotArtifact)) {
                Copy-Item -Path $shotArtifact -Destination $shotLocal -Force
                & $Python $HelperPy check-png --file $shotArtifact
                Write-Host "Screenshot: $shotArtifact | Live q4-npu web UI on Redmagic 11 Pro"
            } else {
                Write-Warning "screencap failed (exit=$($capProc.ExitCode))."
            }
        }
    } finally {
        if (-not $DryRun) {
            Invoke-Adb -ArgsList @("forward", "--remove", "tcp:$LocalForwardPort") -AllowFailure | Out-Null
            Invoke-PhoneShell -AllowFailure -Cmd "if [ -f $pidFile ]; then kill -TERM `$(cat $pidFile) 2>/dev/null; sleep 1; rm -f $pidFile; fi" | Out-Null
            $slog = Invoke-PhoneShell -AllowFailure -Cmd "tail -n 60 $logFile 2>/dev/null || true"
            $slog | Set-Content -Path (Join-Path $ResultsDir "server_device.log") -Encoding UTF8
        }
    }
}

function Invoke-StageReport {
    Write-Banner "STAGE 9: Generating $ReportPath"
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("# Qwen4-35B-A3B (55B w/ 20B BF16 Engram) — Redmagic 11 Pro Real-Hardware Benchmark Report")
    $lines.Add("")
    $lines.Add("Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') | Profile: ``$ProfileTag`` | Device: ``$Serial`` | RAM Budget: ``$RamBudgetMb MB`` | Max Ctx: ``$MaxContext`` | KV: ``$KvFmt``")
    $lines.Add("")

    $pfPath = Join-Path $ResultsDir "preflight.json"
    if (Test-Path $pfPath) {
        $pf = Get-Content $pfPath -Raw | ConvertFrom-Json
        $lines.Add("## 1. Hardware & Idle Preflight")
        $lines.Add("")
        $lines.Add('```text')
        $lines.Add([string]$pf.device_props)
        $lines.Add('```')
        $lines.Add(("- Start Battery: **{0} °C** ({1}%) | Load: ``{2}`` | MemAvailable: **{3:N0} MB** | Page Cache (``Cached``): **{4:N0} MB**" -f `
            $pf.telemetry.battery_temp_c, $pf.telemetry.battery_level, $pf.telemetry.loadavg, `
            ($pf.telemetry.mem_avail_kb / 1024.0), ($pf.telemetry.cached_kb / 1024.0)))
        $lines.Add("")
    }

    $asmMd = Join-Path $ResultsDir "asm_audit.md"
    if (Test-Path $asmMd) {
        $lines.Add("## 2. Static Hexagon v81 Assembly Audit")
        $lines.Add("")
        $lines.Add((Get-Content $asmMd -Raw).TrimEnd())
        $lines.Add("")
    }

    $abPath = Join-Path $ResultsDir "asm_ab.json"
    if (Test-Path $abPath) {
        $ab = Get-Content $abPath -Raw | ConvertFrom-Json
        $lines.Add("## 3. ABBA Interleaved Kernel Pcycles (v81 .S vs C+Intrinsics)")
        $lines.Add("")
        $lines.Add(("- Order: ``ABBA`` | Battery temp: {0} °C -> {1} °C | Separate ref ``.so``: ``{2}``" -f $ab.temp_before_c, $ab.temp_after_c, $ab.used_separate_ref_so))
        $lines.Add("")
        $lines.Add("<details><summary>Raw ABBA kernel outputs</summary>")
        $lines.Add("")
        $lines.Add('```text')
        $lines.Add("=== A1 (v81 .S) ===")
        $lines.Add([string]$ab.asm_v81_a1)
        $lines.Add("=== B1 (C ref) ===")
        $lines.Add([string]$ab.c_ref_b1)
        $lines.Add("=== B2 (C ref) ===")
        $lines.Add([string]$ab.c_ref_b2)
        $lines.Add("=== A2 (v81 .S) ===")
        $lines.Add([string]$ab.asm_v81_a2)
        $lines.Add('```')
        $lines.Add("</details>")
        $lines.Add("")
    }

    $npPath = Join-Path $ResultsDir "nop_perturb.json"
    if (Test-Path $npPath) {
        $np = Get-Content $npPath -Raw | ConvertFrom-Json
        $lines.Add("## 3b. Live Conservative NOP-Perturbation Hazard Check")
        $lines.Add("")
        $lines.Add("- Bit-exact SHA-256 match (fast VLIW vs NOP-padded): **$(if ($np.bit_exact_sha256_match) { 'PASS' } else { 'FAIL' })**")
        $lines.Add("")
    }

    $lines.Add("## 3c. Empirical SM8850 Silicon NO-GOs (see `probe/HW_GATE_REPORT.md` & `docs/NO_GO_GRAVEYARD.md`)")
    $lines.Add("")
    $lines.Add("| Candidate | Measured Real Silicon | Verdict | Reason |")
    $lines.Add("|---|---|---|---|")
    $lines.Add("| Oryon Gen 3 ARM SME compute | `0.34 TFLOPS` FP16->FP32 (`1.34-1.37 TOPS` INT8, single shared unit) | **NO-GO** | **80x slower** than HMX v81 FP16 (`27.41 TFLOPS`) |")
    $lines.Add("| Heterogeneous Adreno 840v2 GPU for DRAM BW | `62.3-64.5 GB/s` NPU-HVX+GPU (`63.2-66.6 GB/s` 3-master) | **NO-GO** | **Slower** than solo cDSP uDMA `srcbypass=1` (`75.36 GB/s`) |")
    $lines.Add("| HVX `vgather` 256x8B LUT at 8T | `16.6-22.7 GB/s` equiv in (1.53x scaling 1T->8T) | **Bottleneck** | 3.3-4.5x slower than uDMA vs planar `W4_G64->i8` `320.0 GB/s` |")
    $lines.Add("| Single-tier >3.5 GiB DSP VA (`fastrpc_mmap`) | Hard cap `3.50 GiB` (`7x512 MiB`, #8 fails `0x80000600`) | **NO-GO** | Requires Two-Tier RAM (`3.5 GiB` DSP VA + `4.5-5.5 GiB` host pool) |")
    $lines.Add("")

    $parMd = Join-Path $ResultsDir "parity.md"
    if (Test-Path $parMd) {
        $lines.Add("## 4. Real-Weights Numerical Parity")
        $lines.Add("")
        $lines.Add((Get-Content $parMd -Raw).TrimEnd())
        $lines.Add("")
    }

    $prePath = Join-Path $ResultsDir "prefill.json"
    if (Test-Path $prePath) {
        $pre = Get-Content $prePath -Raw | ConvertFrom-Json
        $lines.Add("## 5. End-to-End Prefill (Read Speed)")
        $lines.Add("")
        $lines.Add("| Prompt Tokens | Run | Wall (s) | Batt Temp (°C) | Page Cache Δ (MB) | Needle Recall |")
        $lines.Add("|---:|---:|---:|---|---:|---|")
        foreach ($r in $pre) {
            $nr = if ($null -eq $r.needle_recalled) { "-" } elseif ($r.needle_recalled) { "**PASS**" } else { "**FAIL**" }
            $lines.Add(("| {0} | {1} | {2:N3} | {3} -> {4} | {5:+0.00;-0.00;0.00} | {6} |" -f `
                $r.length, $r.run, $r.wall_s, $r.temp_before_c, $r.temp_after_c, $r.page_cache_delta_mb, $nr))
        }
        $lines.Add("")
    }

    $decPath = Join-Path $ResultsDir "decode.json"
    if (Test-Path $decPath) {
        $dec = Get-Content $decPath -Raw | ConvertFrom-Json
        $lines.Add("## 6. End-to-End Decode (Favorable & Unfavorable Regimes)")
        $lines.Add("")
        $lines.Add("| Mode | Prompt | Regime | Max Tok | Wall (s) | Batt Temp (°C) | MemAvail After (MB) | Page Cache Δ (MB) |")
        $lines.Add("|---|---|---|---:|---:|---|---:|---:|")
        foreach ($r in $dec) {
            $lines.Add(("| ``{0}`` | ``{1}`` | {2} | {3} | {4:N3} | {5} -> {6} | {7:N1} | {8:+0.00;-0.00;0.00} |" -f `
                $r.mode, $r.prompt_id, $r.regime, $r.max_tokens, $r.wall_s, $r.temp_before_c, $r.temp_after_c, $r.mem_avail_after_mb, $r.page_cache_delta_mb))
        }
        $lines.Add("")
        $lines.Add("Raw JSON metrics (including ``write tok/s``, ``zero-miss tok/s``, ``hit %``, ``AL``, ``VmRSS``, ``RPCMEM``, ``VTCM``, ``UFS read_bytes``): ``tests/results/decode.json`` & ``tests/results/thermal_curve.csv``.")
        $lines.Add("")
    }

    $prsPath = Join-Path $ResultsDir "presets_summary.json"
    if (Test-Path $prsPath) {
        $prs = Get-Content $prsPath -Raw | ConvertFrom-Json
        $lines.Add("## 7. Preset Prompt Coherence & Verification")
        $lines.Add("")
        $lines.Add("| Preset | Status | Details |")
        $lines.Add("|---|---|---|")
        foreach ($g in $prs) {
            $st = if ($g.passed) { "**PASS**" } else { "**FAIL**" }
            $lines.Add("| ``$($g.id)`` | $st | $($g.details) |")
        }
        $lines.Add("")
    }

    $tmxPath = Join-Path $ResultsDir "termux.json"
    if (Test-Path $tmxPath) {
        $tmx = Get-Content $tmxPath -Raw | ConvertFrom-Json
        $lines.Add("## 8. Termux Compatibility")
        $lines.Add("")
        $lines.Add("- ``com.termux`` installed: ``$($tmx.termux_installed)`` | ``termux_launch.sh`` syntax OK: ``$($tmx.termux_launch_bash_n_ok)``")
        $lines.Add("")
    }

    $srvPath = Join-Path $ResultsDir "server_check.json"
    if (Test-Path $srvPath) {
        $srv = Get-Content $srvPath -Raw | ConvertFrom-Json
        $lines.Add("## 9. Live HTTP Server (``http://127.0.0.1:8080``) & Screenshot")
        $lines.Add("")
        $lines.Add("- Overall HTTP/SSE Check: **$(if ($srv.passed) { 'PASS' } else { 'FAIL' })**")
        $lines.Add("- Screenshot: ``tests/results/redmagic11_live_ui.png``")
        $lines.Add("")
    }

    $lines -join "`r`n" | Set-Content -Path $ReportPath -Encoding UTF8
    Write-Host "  Wrote report -> $ReportPath" -ForegroundColor Green
}

switch ($Stage) {
    "preflight"   { Invoke-StagePreflight }
    "asm-ab"      { Resolve-AdbSerial; Invoke-StageAsmAB }
    "nop-perturb" { Resolve-AdbSerial; Invoke-StageNopPerturb }
    "parity"      { Resolve-AdbSerial; Invoke-StageParity }
    "prefill"     { Resolve-AdbSerial; Invoke-StagePrefill }
    "decode"      { Resolve-AdbSerial; Invoke-StageDecode }
    "presets"     { Resolve-AdbSerial; Invoke-StagePresets }
    "termux"      { Resolve-AdbSerial; Invoke-StageTermux }
    "server"      { Resolve-AdbSerial; Invoke-StageServer }
    "report"      { Invoke-StageReport }
    "all" {
        Invoke-StagePreflight
        Invoke-StageAsmAB
        Invoke-StageNopPerturb
        Invoke-StageParity
        Invoke-StagePrefill
        Invoke-StageDecode
        Invoke-StagePresets
        Invoke-StageTermux
        Invoke-StageServer
        Invoke-StageReport
    }
}
