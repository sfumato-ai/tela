[CmdletBinding()]
param(
    [string]$BuildDir = 'build-sm75',
    [ValidateRange(1, 64)]
    [int]$Jobs = 4,
    [ValidateRange(0, 31)]
    [int]$GpuIndex = 0,
    [switch]$PatchOnly,
    [switch]$ConfigureOnly,
    [switch]$SkipVersionCheck
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Write-Step {
    param([string]$Message)
    Write-Host "`n============================================================" -ForegroundColor DarkCyan
    Write-Host $Message -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor DarkCyan
}

function Require-Command {
    param([string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command '$Name' was not found. Open Visual Studio 2022 Developer PowerShell and verify the tool installation/PATH."
    }
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$File,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    Write-Host ("`n> {0} {1}" -f $File, ($Arguments -join ' ')) -ForegroundColor Gray
    & $File @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        throw "Command failed (exit $code): $File $($Arguments -join ' ')"
    }
}

function Replace-One {
    param(
        [Parameter(Mandatory = $true)][string]$Text,
        [Parameter(Mandatory = $true)][string]$Pattern,
        [Parameter(Mandatory = $true)][string]$Replacement,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $rx = [regex]::new($Pattern, [System.Text.RegularExpressions.RegexOptions]::Singleline)
    $matches = $rx.Matches($Text)
    if ($matches.Count -ne 1) {
        throw "$Label`: expected exactly one source match; found $($matches.Count). No write was performed for this file. Check that the checkout is v0.6.1."
    }
    return $rx.Replace($Text, $Replacement, 1)
}

function Patch-CudaSource {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][int]$ExpectedFormatCalls,
        [Parameter(Mandatory = $true)][string]$FormatIncludeReplacement,
        [Parameter(Mandatory = $true)][object[]]$Operations
    )

    $fullPath = Join-Path $RepoRoot $RelativePath
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "Expected source file not found: $RelativePath"
    }

    $raw = [IO.File]::ReadAllText($fullPath)
    $eol = if ($raw.Contains("`r`n")) { "`r`n" } else { "`n" }
    $text = $raw.Replace("`r`n", "`n")
    $count = [regex]::Matches($text, 'std::format\s*\(').Count

    # Idempotency: allow a clean v0.6.1 file or one already patched by an earlier run.
    if ($count -eq 0) {
        if ($text.Contains('#include <format>')) {
            $text = $text.Replace('#include <format>', $FormatIncludeReplacement)
            $text = $text.Replace("`n", $eol)
            $backup = "$fullPath.sm75.bak"
            if (-not (Test-Path -LiteralPath $backup)) { Copy-Item -LiteralPath $fullPath -Destination $backup }
            [IO.File]::WriteAllText($fullPath, $text, [Text.UTF8Encoding]::new($false))
            Write-Host "Patched stale <format> include: $RelativePath" -ForegroundColor Yellow
        } else {
            Write-Host "Already patched: $RelativePath" -ForegroundColor Green
        }
        return
    }

    if ($count -ne $ExpectedFormatCalls) {
        throw "$RelativePath`: expected $ExpectedFormatCalls std::format calls, found $count. Refusing an ambiguous partial patch."
    }

    if (-not $text.Contains('#include <format>')) {
        throw "$RelativePath`: std::format calls exist but #include <format> is absent. Refusing to patch an unexpected source state."
    }

    # Apply all transformations in memory before changing the file.
    $text = $text.Replace('#include <format>', $FormatIncludeReplacement)
    foreach ($op in $Operations) {
        $text = Replace-One -Text $text -Pattern $op.Pattern -Replacement $op.Replacement -Label "$RelativePath / $($op.Name)"
    }

    if ($text -match 'std::format\s*\(' -or $text.Contains('#include <format>')) {
        throw "$RelativePath`: std::format or <format> remains after patch. File was not written."
    }

    $text = $text.Replace("`n", $eol)
    $backup = "$fullPath.sm75.bak"
    if (-not (Test-Path -LiteralPath $backup)) {
        Copy-Item -LiteralPath $fullPath -Destination $backup
    }
    [IO.File]::WriteAllText($fullPath, $text, [Text.UTF8Encoding]::new($false))
    Write-Host "Patched $RelativePath ($count std::format calls). Backup: $(Split-Path -Leaf $backup)" -ForegroundColor Green
}

Write-Step 'STEP 1/6 — Validate source checkout and build tools'
if (-not (Test-Path (Join-Path $RepoRoot 'native\CMakeLists.txt'))) {
    throw 'Run this script from the root of the Tela source checkout (the folder containing native\CMakeLists.txt).'
}

if (-not $SkipVersionCheck -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $tag = & git -C $RepoRoot describe --tags --exact-match HEAD 2>$null
    $gitExit = $LASTEXITCODE
    if ($gitExit -eq 0 -and ($tag | Out-String).Trim() -ne 'v0.6.1') {
        throw "This script is pinned to Tela v0.6.1, but HEAD is tagged '$tag'. Use the v0.6.1 checkout or pass -SkipVersionCheck only after confirming source compatibility."
    }
    if ($gitExit -ne 0) {
        Write-Warning 'Could not verify an exact Git tag (for example, source archive or untagged checkout). The patcher will still validate every expected source pattern.'
    } else {
        Write-Host "Source tag: $tag" -ForegroundColor Green
    }
} elseif ($SkipVersionCheck) {
    Write-Warning 'Git version check explicitly skipped. Exact source-pattern checks remain enabled.'
} else {
    Write-Warning 'Git is not available; source version cannot be tag-verified. Exact source-pattern checks remain enabled.'
}

foreach ($tool in @('cmake', 'ninja', 'nvcc', 'cl', 'nvidia-smi')) { Require-Command $tool }
if (-not $env:VSCMD_VER) {
    Write-Warning 'VSCMD_VER is not set. This does not look like a VS Developer shell. Use Visual Studio 2022 Developer PowerShell or x64 Native Tools Command Prompt.'
}

Write-Host "Repository : $RepoRoot"
Write-Host "Build dir  : $BuildDir"
Write-Host "Parallel   : $Jobs"
Write-Host "CUDA compiler:" -ForegroundColor Gray
& nvcc --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc --version failed.' }
Write-Host "CMake:" -ForegroundColor Gray
& cmake --version
if ($LASTEXITCODE -ne 0) { throw 'cmake --version failed.' }
Write-Host "Ninja:" -ForegroundColor Gray
& ninja --version
if ($LASTEXITCODE -ne 0) { throw 'ninja --version failed.' }

$nvccText = (& nvcc --version | Out-String)
if ($nvccText -notmatch 'release\s+(\d+)\.(\d+)') { throw 'Could not parse CUDA Toolkit version from nvcc.' }
$cudaMajor = [int]$Matches[1]
$cudaMinor = [int]$Matches[2]
if (($cudaMajor -lt 12) -or ($cudaMajor -eq 12 -and $cudaMinor -lt 8)) {
    throw "CUDA Toolkit 12.8+ is required; detected $cudaMajor.$cudaMinor."
}
$nvccArchList = (& nvcc --list-gpu-arch 2>$null | Out-String)
if ($LASTEXITCODE -ne 0 -or $nvccArchList -notmatch '(?m)^compute_75\s*$') {
    throw 'This nvcc does not list compute_75. Verify CUDA Toolkit installation before building for RTX 2080 Ti.'
}

$cmakeText = (& cmake --version | Out-String)
if ($cmakeText -notmatch 'cmake version\s+(\d+)\.(\d+)') { throw 'Could not parse CMake version.' }
$cmakeMajor = [int]$Matches[1]
$cmakeMinor = [int]$Matches[2]
if (($cmakeMajor -lt 3) -or ($cmakeMajor -eq 3 -and $cmakeMinor -lt 28)) {
    throw "CMake 3.28+ is required; detected $cmakeMajor.$cmakeMinor."
}

$gpuName = (& nvidia-smi -i $GpuIndex --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
if ($LASTEXITCODE -ne 0 -or -not $gpuName) { throw "Cannot query GPU index $GpuIndex with nvidia-smi." }
Write-Host "GPU[$GpuIndex]: $gpuName" -ForegroundColor Green
if ($gpuName -notmatch 'RTX 2080 Ti') {
    throw "GPU index $GpuIndex is '$gpuName', not an RTX 2080 Ti. Choose the correct -GpuIndex."
}

Write-Step 'STEP 2/6 — Patch v0.6.1 CUDA std::format / MSVC-NVCC incompatibilities'

# calibrate_int4.cu: one multi-field cache key and two LoRA cache-key fragments.
$calOps = @(
    [pscustomobject]@{
        Name = 'calibration cache key';
        Pattern = 'sha\.update_str\(std::format\(\s*"h3_hsvdquant_w4a4_v4\|.*?cfg\.alpha\s*\)\s*\);';
        Replacement = @'
std::ostringstream cache_key;
cache_key.imbue(std::locale::classic());
cache_key << "h3_hsvdquant_w4a4_v4|rmid=" << cfg.rank
          << "|rbnd=" << cfg.boundary_rank
          << "|bblk=" << cfg.boundary_blocks
          << "|gamma=" << std::fixed << std::setprecision(3) << cfg.gamma
          << "|damp=" << std::setprecision(4) << cfg.damping
          << "|iters=" << cfg.iters
          << "|clip=" << std::setprecision(3) << cfg.clip_w
          << "|dgptq=" << (cfg.diag_gptq ? 1 : 0)
          << "|group=" << cfg.group_size
          << "|hadamard=walsh|alpha=" << std::setprecision(3) << cfg.alpha
          << "|stat=rms|";
sha.update_str(cache_key.str());
'@
    },
    [pscustomobject]@{
        Name = 'LoRA strength cache key';
        Pattern = 'sha\.update_str\(std::format\(":\{:\.6f\}",\s*e\.strength\)\);';
        Replacement = @'
std::ostringstream lora_strength_key;
lora_strength_key.imbue(std::locale::classic());
lora_strength_key << ':' << std::fixed << std::setprecision(6) << e.strength;
sha.update_str(lora_strength_key.str());
'@
    },
    [pscustomobject]@{
        Name = 'named LoRA cache key';
        Pattern = 'sha\.update_str\(std::format\("\{\}:\{:\.6f\}:\{\}",\s*e\.name,\s*e\.strength,\s*e\.size\)\);';
        Replacement = @'
std::ostringstream named_lora_key;
named_lora_key.imbue(std::locale::classic());
named_lora_key << e.name << ':' << std::fixed << std::setprecision(6)
               << e.strength << ':' << e.size;
sha.update_str(named_lora_key.str());
'@
    }
)
Patch-CudaSource -RelativePath 'native\src\kernels\linear\calibrate_int4.cu' -ExpectedFormatCalls 3 -FormatIncludeReplacement "#include <iomanip>`n#include <locale>`n#include <sstream>" -Operations $calOps

# plan/cache.cu: cache diagnostic messages only; preserve fixed two-decimal GiB output.
$cacheOps = @(
    [pscustomobject]@{
        Name = 'reuse-cache diagnostic';
        Pattern = 'log\("reuse_cache",\s*std::format\("capped blocks=\{\}/\{\} need_gib=\{:\.2f\} cap_gib=\{:\.2f\}",\s*fit,\s*blocks,\s*double\(need\)\s*/\s*\(1024\.0\s*\*\s*1024\.0\s*\*\s*1024\.0\),\s*double\(cap\)\s*/\s*\(1024\.0\s*\*\s*1024\.0\s*\*\s*1024\.0\)\s*\)\s*\);';
        Replacement = @'
std::ostringstream reuse_cache_msg;
reuse_cache_msg.imbue(std::locale::classic());
reuse_cache_msg << "capped blocks=" << fit << '/' << blocks
                << " need_gib=" << std::fixed << std::setprecision(2)
                << double(need) / (1024.0 * 1024.0 * 1024.0)
                << " cap_gib=" << double(cap) / (1024.0 * 1024.0 * 1024.0);
log("reuse_cache", reuse_cache_msg.str());
'@
    },
    [pscustomobject]@{
        Name = 'reblock-cache diagnostic';
        Pattern = 'log\("reblock_cache",\s*std::format\("disabled need_gib=\{:\.2f\} cap_gib=\{:\.2f\}",\s*double\(need\)\s*/\s*\(1024\.0\s*\*\s*1024\.0\s*\*\s*1024\.0\),\s*double\(cap\)\s*/\s*\(1024\.0\s*\*\s*1024\.0\s*\*\s*1024\.0\)\s*\)\s*\);';
        Replacement = @'
std::ostringstream reblock_cache_msg;
reblock_cache_msg.imbue(std::locale::classic());
reblock_cache_msg << "disabled need_gib=" << std::fixed << std::setprecision(2)
                  << double(need) / (1024.0 * 1024.0 * 1024.0)
                  << " cap_gib=" << double(cap) / (1024.0 * 1024.0 * 1024.0);
log("reblock_cache", reblock_cache_msg.str());
'@
    }
)
Patch-CudaSource -RelativePath 'native\src\plan\cache.cu' -ExpectedFormatCalls 2 -FormatIncludeReplacement "#include <iomanip>`n#include <locale>`n#include <sstream>" -Operations $cacheOps

# models/common/hessian.cu: preserve the block_00.bin minimum two-digit filename pattern.
$hessianOps = @(
    [pscustomobject]@{
        Name = 'block filename helper';
        Pattern = 'constexpr int k_threads = 256;';
        Replacement = @'
constexpr int k_threads = 256;

std::string block_bin_filename(int block) {
  char name[32]{};
  std::snprintf(name, sizeof(name), "block_%02d.bin", block);
  return name;
}
'@
    },
    [pscustomobject]@{ Name = 'block file path'; Pattern = 'std::format\("block_\{:02d\}\.bin",\s*block\)'; Replacement = 'block_bin_filename(block)' },
    [pscustomobject]@{ Name = 'manifest block filename'; Pattern = 'std::format\("block_\{:02d\}\.bin",\s*spec\.block\)'; Replacement = 'block_bin_filename(spec.block)' }
)
Patch-CudaSource -RelativePath 'native\src\models\common\hessian.cu' -ExpectedFormatCalls 2 -FormatIncludeReplacement '#include <string>' -Operations $hessianOps

# models/common/horizon_basis.cu: replace diagnostics and {:g} metadata formatting.
$horizonOps = @(
    [pscustomobject]@{
        Name = 'general float formatter';
        Pattern = 'constexpr int k_coeff_tile = 256, k_threads = 256;';
        Replacement = @'
constexpr int k_coeff_tile = 256, k_threads = 256;

std::string format_general(float value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::defaultfloat << std::setprecision(6) << value;
  return out.str();
}
'@
    },
    [pscustomobject]@{
        Name = 'unsupported metadata diagnostic';
        Pattern = 'std::format\("\{\}: unsupported __metadata__\.horizon_basis ''\{\}'' \(expected ''triangular''\)",\s*path\.string\(\),\s*\*k\)';
        Replacement = @'
path.string() + ": unsupported __metadata__.horizon_basis '" + std::string(*k) + "' (expected 'triangular')"
'@
    },
    [pscustomobject]@{
        Name = 'orphaned basis tensor diagnostic';
        Pattern = 'std::format\("\{\}: orphaned basis_proj tensor ''\{\}'' has no matching lora_A/lora_down",\s*path\.string\(\),\s*name\)';
        Replacement = @'
path.string() + ": orphaned basis_proj tensor '" + name + "' has no matching lora_A/lora_down"
'@
    },
    [pscustomobject]@{
        Name = 'missing required stream diagnostic';
        Pattern = 'std::format\("\{\}: missing required horizon basis stream \{\}\.lora_\{\{A,B\}\}\.weight",\s*path\.string\(\),\s*sp\.stem\)';
        Replacement = @'
path.string() + ": missing required horizon basis stream " + std::string(sp.stem) + ".lora_{A,B}.weight"
'@
    },
    [pscustomobject]@{
        Name = 'missing up-weight diagnostic';
        Pattern = 'std::format\("\{\}: \{\} has no matching up weight",\s*path\.string\(\),\s*found->a_name\)';
        Replacement = 'path.string() + ": " + found->a_name + " has no matching up weight"'
    },
    [pscustomobject]@{
        Name = 'shape/dtype diagnostic';
        Pattern = 'std::format\("\{\}: \{\} shape/dtype mismatch \(A=\{\}, B=\{\}, need in_dim=\{\}, B rows divisible by \{\}\)",\s*path\.string\(\),\s*sp\.stem,\s*format_shape\(a\.shape\),\s*format_shape\(b\.shape\),\s*sp\.in_dim,\s*sp\.out_dim\)';
        Replacement = @'
path.string() + ": " + std::string(sp.stem) + " shape/dtype mismatch (A=" + format_shape(a.shape) + ", B=" + format_shape(b.shape) + ", need in_dim=" + std::to_string(sp.in_dim) + ", B rows divisible by " + std::to_string(sp.out_dim) + ")"
'@
    },
    [pscustomobject]@{
        Name = 'final-step scale metadata';
        Pattern = 'std::format\("\{:g\}",\s*m\.final_step_scale\)';
        Replacement = 'format_general(m.final_step_scale)'
    }
)
Patch-CudaSource -RelativePath 'native\src\models\common\horizon_basis.cu' -ExpectedFormatCalls 6 -FormatIncludeReplacement "#include <iomanip>`n#include <locale>`n#include <sstream>" -Operations $horizonOps

Write-Step 'STEP 3/6 — Scan CUDA source for remaining std::format calls'
$scanExtensions = @('.cu', '.cuh')
$sourceFiles = Get-ChildItem (Join-Path $RepoRoot 'native\src') -Recurse -File | Where-Object { $scanExtensions -contains $_.Extension }
$remaining = $sourceFiles | Select-String -Pattern 'std::format\s*\('
if ($remaining) {
    $remaining | Format-Table Path, LineNumber, Line -Wrap | Out-Host
    throw 'Unpatched std::format calls remain in CUDA-relevant source files. Stop here; do not compile until reviewed.'
}
Write-Host 'No std::format calls remain in native/src .cu/.cuh files.' -ForegroundColor Green

if ($PatchOnly) {
    Write-Host 'PatchOnly requested; source patching is complete. Configure/build skipped.' -ForegroundColor Yellow
    exit 0
}

Write-Step 'STEP 4/6 — Configure a clean sm_75 Release build (tests disabled)'
$nativeDir = Join-Path $RepoRoot 'native'
if ([IO.Path]::IsPathRooted($BuildDir)) {
    $buildPath = [IO.Path]::GetFullPath($BuildDir)
} else {
    $buildPath = [IO.Path]::GetFullPath((Join-Path $RepoRoot $BuildDir))
}

$cachePath = Join-Path $buildPath 'CMakeCache.txt'
if (Test-Path -LiteralPath $cachePath) {
    $generatorLine = Select-String -LiteralPath $cachePath -Pattern '^CMAKE_GENERATOR:INTERNAL=' | Select-Object -First 1
    if ($generatorLine -and $generatorLine.Line -ne 'CMAKE_GENERATOR:INTERNAL=Ninja') {
        throw "Build directory '$buildPath' was configured with a non-Ninja generator. Choose a fresh -BuildDir such as build-sm75-ninja."
    }
}

$configArgs = @(
    '-S', $nativeDir,
    '-B', $buildPath,
    '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_CUDA_ARCHITECTURES:STRING=75',
    '-DTELA_TESTS:BOOL=OFF',
    '-DTELA_ROOFLINE_BENCH:BOOL=OFF'
)
Invoke-Native -File 'cmake' -Arguments $configArgs

$cache = [IO.File]::ReadAllText($cachePath)
$requiredCacheEntries = @(
    'CMAKE_CUDA_ARCHITECTURES:STRING=75',
    'TELA_TESTS:BOOL=OFF',
    'TELA_ROOFLINE_BENCH:BOOL=OFF'
)
foreach ($entry in $requiredCacheEntries) {
    if (-not $cache.Contains($entry)) {
        throw "CMakeCache verification failed: expected '$entry'."
    }
}
Write-Host 'CMakeCache verified: CUDA arch 75, tests OFF, roofline benchmark OFF.' -ForegroundColor Green

if ($ConfigureOnly) {
    Write-Host 'ConfigureOnly requested; build skipped.' -ForegroundColor Yellow
    exit 0
}

Write-Step 'STEP 5/6 — Compile the tela-cli product target'
Invoke-Native -File 'cmake' -Arguments @('--build', $buildPath, '--target', 'tela-cli', '--parallel', "$Jobs")

Write-Step 'STEP 6/6 — Locate and verify the built executable'
$exe = Get-ChildItem -LiteralPath $buildPath -Recurse -File -Filter 'tela.exe' | Select-Object -First 1
if (-not $exe) {
    throw "Build command completed but tela.exe was not found under '$buildPath'. Inspect the CMake build output."
}

Write-Host "Built executable: $($exe.FullName)" -ForegroundColor Green
Invoke-Native -File $exe.FullName -Arguments @('--version')
Write-Host "`nBuild completed. Use this exact executable path for rendering; do not accidentally call an older tela.exe from PATH." -ForegroundColor Green
Write-Host $exe.FullName -ForegroundColor Yellow
Write-Host 'Next: run tela.exe doctor --json, then test with your existing TELA_MODELS directory.'
