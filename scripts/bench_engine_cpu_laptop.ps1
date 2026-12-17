param(
    [Parameter(Mandatory = $true)] [string] $Trained,
    [string] $Large = "",
    [string] $Build = "build",
    [string] $Threads = "1,2,4,8",
    [switch] $AllowBattery
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$bench = Join-Path $Build "bench\bench_engine_cpu.exe"
if (-not (Test-Path $bench)) { throw "No existe ${bench}: compilar antes con 'cmake --build $Build --target bench_engine_cpu'" }
$buildType = (Select-String -Path (Join-Path $Build "CMakeCache.txt") -Pattern "^CMAKE_BUILD_TYPE:STRING=(.*)$").Matches.Groups[1].Value
if ($buildType -ne "Release") { throw "El build en $Build es '$buildType': medir solo en Release" }
foreach ($w in @($Trained, $Large)) { if ($w -and -not (Test-Path $w)) { throw "No existe $w" } }

$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
$onAc = (-not $battery) -or ($battery.BatteryStatus -eq 2)
if (-not $onAc -and -not $AllowBattery) { throw "La laptop está con batería: enchufarla (o pasar -AllowBattery para una prueba no válida para el informe)" }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = Join-Path $root "results\raw\$stamp\engine_cpu_laptop"
New-Item -ItemType Directory -Force $out | Out-Null

$overlay = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes" -ErrorAction SilentlyContinue).ActiveOverlayAcPowerScheme
$powerMode = switch ($overlay) {
    "ded574b5-45a0-4f42-8737-46345c09c238" { "Mejor rendimiento" }
    "961cc777-2547-4f9d-8174-7d86181b8a7a" { "Mejor eficiencia energética" }
    { -not $_ -or $_ -eq "00000000-0000-0000-0000-000000000000" } { "Equilibrado" }
    default { "desconocido ($overlay)" }
}$cpu = Get-CimInstance Win32_Processor
$os = Get-CimInstance Win32_OperatingSystem
$gpp = (& g++ --version 2>$null | Select-Object -First 1)
$info = @(
    "CPU: $($cpu.Name)",
    "Núcleos físicos: $($cpu.NumberOfCores) · hilos lógicos: $($cpu.NumberOfLogicalProcessors) · frecuencia base: $($cpu.MaxClockSpeed) MHz",
    "Memoria: {0:N1} GB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB),
    "Sistema: $($os.Caption) $($os.Version)",
    "Energía: " + $(if ($onAc) { "enchufada" } else { "BATERÍA (no válida para el informe)" }),
    "Plan de energía: " + ((powercfg /getactivescheme) -replace '^.*\((.*)\)\s*$', '$1'),
    "Modo de energía (Windows 11, enchufada): " + $powerMode,
    "Compilador: $gpp · build $Build ($buildType)",
    "Commit: " + (git log --oneline -n 1)
)
$info | Set-Content -Encoding UTF8 (Join-Path $out "env.txt")
$info | ForEach-Object { Write-Host $_ }

$cmdArgs = @("--out", $out, "--threads", $Threads,
    "--weights", $Trained, "--name", "trained", "--prefill", "256", "--decode-from", "128", "--decode", "32")
if ($Large) {
    $cmdArgs += @("--weights", $Large, "--name", "scale_1024x12_c2048", "--prefill", "64", "--decode-from", "128",
        "--decode", "8", "--warmup", "1", "--runs", "3")
}
Write-Host "`n$bench $($cmdArgs -join ' ')`n"
& $bench @cmdArgs
if ($LASTEXITCODE -ne 0) { throw "bench_engine_cpu terminó con código $LASTEXITCODE" }
Write-Host "`nresultados en $out"
