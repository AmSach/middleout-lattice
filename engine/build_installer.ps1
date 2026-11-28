$ErrorActionPreference = "Stop"
$mingw = "C:\Users\amans\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$env:PATH = "$mingw;$env:PATH"

$root = "E:\middleout-lattice"
$dist = "$root\dist"
$eng  = "$root\engine"
$bld  = "$eng\build"

New-Item -ItemType Directory -Path $bld -Force | Out-Null

$bundleRaw  = "$bld\installer_bundle.bin"
$bundleLmrc = "$bld\installer_payload.lmrc"

$files = @(
    "lattice_gui.exe",
    "lattice_cli.exe",
    "sst_mrc_engine.exe",
    "liblattice_engine.dll",
    "libzstd.dll",
    "lattice.ico",
    "README.md",
    "LICENSE",
    "BENCHMARKS_LEADERBOARD.md",
    "register_lattice.reg",
    "install_file_type.bat"
)

python -c "
import os, struct
dist = r'$dist'
files = $(($files | ForEach-Object { "'$_'" }) -join ', ')
out_path = r'$bundleRaw'
files = [$(($files | ForEach-Object { "'$_'" }) -join ', ')]
with open(out_path, 'wb') as out:
    out.write(struct.pack('<I', len(files)))
    for fn in files:
        fp = os.path.join(dist, fn)
        data = open(fp, 'rb').read()
        nb = fn.encode('utf-8')
        out.write(struct.pack('<I', len(nb)))
        out.write(nb)
        out.write(struct.pack('<Q', len(data)))
        out.write(data)
print('Bundled', len(files), 'files ->', os.path.getsize(out_path), 'bytes')
"

& "$dist\sst_mrc_engine.exe" compress $bundleRaw $bundleLmrc --best
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ("Compressed installer payload: {0} bytes" -f (Get-Item $bundleLmrc).Length)

& "$mingw\windres.exe" "$eng\lattice_installer.rc" -O coff -o "$bld\lattice_installer.res"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$setupDist = "$dist\MiddleoutLattice_Setup.exe"
$setupRoot = "$root\MiddleoutLattice_Setup.exe"

& "$mingw\g++.exe" -O3 -march=haswell -mavx2 '-msse4.2' -pthread -mwindows -static `
    "$eng\lattice_installer.cpp" "$bld\lattice_installer.res" `
    -o $setupDist -lcomctl32 -lole32 -lshell32 -luuid -ldwmapi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item $setupDist $setupRoot -Force
Write-Host ("Built standalone installer: {0} ({1:N0} bytes)" -f $setupDist, (Get-Item $setupDist).Length)
