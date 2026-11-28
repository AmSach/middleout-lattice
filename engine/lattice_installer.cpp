/**
 * @file lattice_installer.cpp
 * @brief Standalone Native Windows Setup Wizard for Middleout Lattice Studio
 *
 * Self-contained single-EXE installer compressed with our own LMRC/LM4 engine.
 * Supports interactive Dark-Theme Win32 Setup UI as well as silent /S /D=<path>.
 */

#define WIN32_LEAN_AND_MEAN
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <commctrl.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <shellapi.h>
#include <dwmapi.h>
#include <string>
#include <vector>
#include <thread>
#include <fstream>
#include <cstring>

#define SST_MRC_NO_MAIN
#include "sst_mrc_engine.cpp"

#define IDI_SETUP_ICON 101
#define IDR_PAYLOAD    102

enum {
    ID_EDIT_DIR      = 301,
    ID_BTN_BROWSE    = 302,
    ID_CHK_DESKTOP   = 303,
    ID_CHK_STARTMENU = 304,
    ID_CHK_PATH      = 305,
    ID_CHK_ASSOC     = 306,
    ID_CHK_LAUNCH    = 307,
    ID_PROGRESS_INST = 308,
    ID_LBL_INST_STAT = 309,
    ID_BTN_INSTALL   = 310,
    ID_BTN_CLOSE     = 311,
};

static const COLORREF CLR_BG     = RGB(10,  10,  26);
static const COLORREF CLR_CARD   = RGB(18,  18,  40);
static const COLORREF CLR_BORDER = RGB(40,  40,  80);
static const COLORREF CLR_ACCENT = RGB(0,   229, 255);
static const COLORREF CLR_TEXT   = RGB(230, 230, 255);
static const COLORREF CLR_MUTED  = RGB(130, 130, 170);

static HWND hMainWnd = NULL;
static HWND hEditDir = NULL, hBtnBrowse = NULL;
static HWND hChkDesktop = NULL, hChkStartMenu = NULL, hChkPath = NULL, hChkAssoc = NULL, hChkLaunch = NULL;
static HWND hProgress = NULL, hLblStatus = NULL, hBtnInstall = NULL, hBtnClose = NULL;
static HBRUSH hBrushBg = NULL, hBrushCard = NULL;
static HFONT hFontMain = NULL, hFontTitle = NULL, hFontSmall = NULL;
static bool g_installing = false, g_done = false;

static std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, NULL, 0);
    std::vector<wchar_t> buf(n);
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, buf.data(), n);
    return std::wstring(buf.data());
}

static std::wstring GetWndText(HWND h) {
    int n = GetWindowTextLengthW(h);
    if (n <= 0) return L"";
    std::vector<wchar_t> buf(n + 1);
    GetWindowTextW(h, buf.data(), n + 1);
    return std::wstring(buf.data());
}

static void EnsureDirs(const std::wstring& dir) {
    size_t pos = 0;
    while ((pos = dir.find_first_of(L"\\/", pos + 1)) != std::wstring::npos) {
        std::wstring sub = dir.substr(0, pos);
        if (!sub.empty() && sub.back() != L':') CreateDirectoryW(sub.c_str(), NULL);
    }
    CreateDirectoryW(dir.c_str(), NULL);
}

static bool CreateShortcutW(const std::wstring& target, const std::wstring& lnkPath,
                            const std::wstring& workDir, const std::wstring& iconPath,
                            const std::wstring& desc) {
    IShellLinkW* psl = NULL;
    HRESULT hr = CoCreateInstance(CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER, IID_IShellLinkW, (void**)&psl);
    if (FAILED(hr) || !psl) return false;
    psl->SetPath(target.c_str());
    psl->SetWorkingDirectory(workDir.c_str());
    psl->SetIconLocation(iconPath.c_str(), 0);
    psl->SetDescription(desc.c_str());
    IPersistFile* ppf = NULL;
    bool ok = false;
    if (SUCCEEDED(psl->QueryInterface(IID_IPersistFile, (void**)&ppf)) && ppf) {
        ok = SUCCEEDED(ppf->Save(lnkPath.c_str(), TRUE));
        ppf->Release();
    }
    psl->Release();
    return ok;
}

static void RegSetStr(HKEY root, const std::wstring& subkey, const std::wstring& name, const std::wstring& val) {
    HKEY hKey = NULL;
    if (RegCreateKeyExW(root, subkey.c_str(), 0, NULL, 0, KEY_WRITE, NULL, &hKey, NULL) == ERROR_SUCCESS) {
        RegSetValueExW(hKey, name.empty() ? NULL : name.c_str(), 0, REG_SZ,
                       reinterpret_cast<const BYTE*>(val.c_str()),
                       static_cast<DWORD>((val.size() + 1) * sizeof(wchar_t)));
        RegCloseKey(hKey);
    }
}

static void AddToUserPath(const std::wstring& dir) {
    HKEY hKey = NULL;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Environment", 0, KEY_READ | KEY_WRITE, &hKey) != ERROR_SUCCESS) return;
    wchar_t buf[32768] = {0};
    DWORD sz = sizeof(buf), type = 0;
    std::wstring cur;
    if (RegQueryValueExW(hKey, L"Path", NULL, &type, reinterpret_cast<BYTE*>(buf), &sz) == ERROR_SUCCESS) {
        cur = buf;
    }
    std::wstring lowCur = cur, lowDir = dir;
    for (auto& c : lowCur) c = towlower(c);
    for (auto& c : lowDir) c = towlower(c);
    if (lowCur.find(lowDir) == std::wstring::npos) {
        if (!cur.empty() && cur.back() != L';') cur += L';';
        cur += dir;
        RegSetValueExW(hKey, L"Path", 0, REG_EXPAND_SZ,
                       reinterpret_cast<const BYTE*>(cur.c_str()),
                       static_cast<DWORD>((cur.size() + 1) * sizeof(wchar_t)));
        SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, (LPARAM)L"Environment", SMTO_ABORTIFHUNG, 500, NULL);
    }
    RegCloseKey(hKey);
}

static void RegisterFileAssociations(const std::wstring& dir) {
    std::wstring cli = L"\"" + dir + L"\\lattice_cli.exe\"";
    std::wstring gui = L"\"" + dir + L"\\lattice_gui.exe\"";
    std::wstring ico = dir + L"\\lattice.ico";

    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\.lattice", L"", L"MiddleoutLattice.Archive");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\.lat", L"", L"MiddleoutLattice.Archive");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\.lmrc", L"", L"MiddleoutLattice.LMRC");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\.mscprc", L"", L"MiddleoutLattice.LMRC");

    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.Archive", L"", L"Middleout Lattice Archive");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.Archive\\DefaultIcon", L"", ico);
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.Archive\\shell\\open\\command", L"", gui + L" \"%1\"");

    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.LMRC", L"", L"Middleout Pure LMRC Stream");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.LMRC\\DefaultIcon", L"", ico);
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Classes\\MiddleoutLattice.LMRC\\shell\\open\\command", L"", gui + L" \"%1\"");
    (void)cli;
    SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, NULL, NULL);
}

static bool RunInstall(const std::wstring& installDir, bool mkDesktop, bool mkStart,
                       bool addPath, bool regAssoc, std::wstring& errMsg) {
    HRSRC hRes = FindResourceW(NULL, MAKEINTRESOURCEW(IDR_PAYLOAD), RT_RCDATA);
    if (!hRes) { errMsg = L"Embedded installer payload not found."; return false; }
    HGLOBAL hData = LoadResource(NULL, hRes);
    DWORD compSz = SizeofResource(NULL, hRes);
    const uint8_t* compPtr = static_cast<const uint8_t*>(LockResource(hData));
    if (!compPtr || compSz == 0) { errMsg = L"Failed to load embedded payload."; return false; }

    if (hLblStatus) SetWindowTextW(hLblStatus, L"Decompressing payload with LMRC/LM4 engine...");
    if (hProgress) SendMessageW(hProgress, PBM_SETPOS, 15, 0);

    std::vector<uint8_t> compVec(compPtr, compPtr + compSz);
    std::vector<uint8_t> bundle = sst_mrc::lmrc_decompress(compVec);
    if (bundle.size() < 4) { errMsg = L"Failed to decompress embedded payload."; return false; }

    EnsureDirs(installDir);

    auto read_u32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bundle.data() + off, 4);
        return v;
    };
    auto read_u64 = [&](size_t off) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, bundle.data() + off, 8);
        return v;
    };

    uint32_t count = read_u32(0);
    size_t cursor = 4;
    for (uint32_t i = 0; i < count; ++i) {
        if (cursor + 4 > bundle.size()) { errMsg = L"Corrupted bundle header."; return false; }
        uint32_t nlen = read_u32(cursor); cursor += 4;
        if (cursor + nlen + 8 > bundle.size()) { errMsg = L"Corrupted bundle entry."; return false; }
        std::string relUtf8(reinterpret_cast<const char*>(bundle.data() + cursor), nlen);
        cursor += nlen;
        uint64_t fsz = read_u64(cursor); cursor += 8;
        if (cursor + fsz > bundle.size()) { errMsg = L"Corrupted bundle file data."; return false; }

        std::wstring outPath = installDir + L"\\" + Utf8ToWide(relUtf8);
        size_t sl = outPath.find_last_of(L"\\/");
        if (sl != std::wstring::npos) EnsureDirs(outPath.substr(0, sl));

        if (hLblStatus) SetWindowTextW(hLblStatus, (L"Extracting " + Utf8ToWide(relUtf8) + L"...").c_str());
        std::ofstream out(outPath.c_str(), std::ios::binary);
        if (!out.is_open()) { errMsg = L"Cannot write file: " + outPath; return false; }
        if (fsz > 0) out.write(reinterpret_cast<const char*>(bundle.data() + cursor), static_cast<std::streamsize>(fsz));
        out.close();
        cursor += static_cast<size_t>(fsz);

        if (hProgress) {
            int pct = 20 + static_cast<int>((70ULL * (i + 1)) / std::max(1U, count));
            SendMessageW(hProgress, PBM_SETPOS, pct, 0);
        }
    }

    // Write clean uninstaller batch script
    {
        std::wstring uninst = installDir + L"\\uninstall.bat";
        std::ofstream u(uninst.c_str());
        if (u.is_open()) {
            u << "@echo off\r\n"
              << "reg delete \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice\" /f >nul 2>&1\r\n"
              << "del /q \"%USERPROFILE%\\Desktop\\Middleout Lattice.lnk\" >nul 2>&1\r\n"
              << "rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Middleout Lattice\" >nul 2>&1\r\n"
              << "cd /d \"%TEMP%\"\r\n"
              << "rmdir /s /q \"%~dp0\"\r\n";
            u.close();
        }
    }

    std::wstring guiExe = installDir + L"\\lattice_gui.exe";
    std::wstring icoPath = installDir + L"\\lattice.ico";

    if (mkDesktop) {
        wchar_t desk[MAX_PATH];
        if (SUCCEEDED(SHGetFolderPathW(NULL, CSIDL_DESKTOPDIRECTORY, NULL, 0, desk))) {
            CreateShortcutW(guiExe, std::wstring(desk) + L"\\Middleout Lattice.lnk",
                            installDir, icoPath, L"Middleout Lattice Compression Studio");
        }
    }
    if (mkStart) {
        wchar_t sm[MAX_PATH];
        if (SUCCEEDED(SHGetFolderPathW(NULL, CSIDL_PROGRAMS, NULL, 0, sm))) {
            std::wstring folder = std::wstring(sm) + L"\\Middleout Lattice";
            EnsureDirs(folder);
            CreateShortcutW(guiExe, folder + L"\\Middleout Lattice.lnk",
                            installDir, icoPath, L"Middleout Lattice Compression Studio");
        }
    }
    if (addPath) AddToUserPath(installDir);
    if (regAssoc) RegisterFileAssociations(installDir);

    // Add/Remove Programs entry
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"DisplayName", L"Middleout Lattice Studio");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"DisplayVersion", L"2.5.0");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"Publisher", L"Middleout-Lattice Project");
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"DisplayIcon", icoPath);
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"InstallLocation", installDir);
    RegSetStr(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MiddleoutLattice", L"UninstallString", L"\"" + installDir + L"\\uninstall.bat\"");

    if (hProgress) SendMessageW(hProgress, PBM_SETPOS, 100, 0);
    if (hLblStatus) SetWindowTextW(hLblStatus, L"Installation complete!");
    return true;
}

static LRESULT CALLBACK WndProc(HWND hWnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        hBrushBg = CreateSolidBrush(CLR_BG);
        hBrushCard = CreateSolidBrush(CLR_CARD);
        hFontMain = CreateFontW(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        hFontTitle = CreateFontW(20, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        hFontSmall = CreateFontW(13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

        HMODULE hDwm = GetModuleHandleW(L"dwmapi.dll");
        if (!hDwm) hDwm = LoadLibraryW(L"dwmapi.dll");
        if (hDwm) {
            typedef HRESULT(WINAPI* PFN_Dwm)(HWND, DWORD, LPCVOID, DWORD);
            auto pfn = reinterpret_cast<PFN_Dwm>(reinterpret_cast<void*>(GetProcAddress(hDwm, "DwmSetWindowAttribute")));
            if (pfn) { BOOL d = TRUE; pfn(hWnd, 20, &d, sizeof(d)); }
        }

        wchar_t localApp[MAX_PATH] = {0};
        SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, localApp);
        std::wstring defDir = std::wstring(localApp) + L"\\MiddleoutLattice";

        HWND lblSub = CreateWindowW(L"STATIC", L"Includes Lattice Full Engine (BWT/Zstd/Brotli), Pure Custom LMRC/LM4, Legacy MS-CPRC, CLI & GUI",
            WS_CHILD | WS_VISIBLE, 22, 48, 530, 20, hWnd, NULL, NULL, NULL);
        HWND lblDir = CreateWindowW(L"STATIC", L"Destination Folder:", WS_CHILD | WS_VISIBLE, 22, 84, 150, 20, hWnd, NULL, NULL, NULL);
        hEditDir = CreateWindowW(L"EDIT", defDir.c_str(), WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL,
            22, 108, 420, 26, hWnd, (HMENU)ID_EDIT_DIR, NULL, NULL);
        hBtnBrowse = CreateWindowW(L"BUTTON", L"Browse...", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            452, 107, 100, 28, hWnd, (HMENU)ID_BTN_BROWSE, NULL, NULL);

        hChkDesktop   = CreateWindowW(L"BUTTON", L"Create Desktop Shortcut", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
            22, 154, 240, 22, hWnd, (HMENU)ID_CHK_DESKTOP, NULL, NULL);
        hChkStartMenu = CreateWindowW(L"BUTTON", L"Create Start Menu Shortcut", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
            280, 154, 260, 22, hWnd, (HMENU)ID_CHK_STARTMENU, NULL, NULL);
        hChkPath      = CreateWindowW(L"BUTTON", L"Add CLI Tools to User PATH", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
            22, 182, 240, 22, hWnd, (HMENU)ID_CHK_PATH, NULL, NULL);
        hChkAssoc     = CreateWindowW(L"BUTTON", L"Associate .lattice and .lmrc files", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
            280, 182, 260, 22, hWnd, (HMENU)ID_CHK_ASSOC, NULL, NULL);
        hChkLaunch    = CreateWindowW(L"BUTTON", L"Launch Middleout Lattice Studio after setup", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
            22, 212, 340, 22, hWnd, (HMENU)ID_CHK_LAUNCH, NULL, NULL);

        for (HWND h : { hChkDesktop, hChkStartMenu, hChkPath, hChkAssoc, hChkLaunch }) {
            SendMessageW(h, BM_SETCHECK, BST_CHECKED, 0);
        }

        hProgress = CreateWindowW(PROGRESS_CLASSW, L"", WS_CHILD | WS_VISIBLE | PBS_SMOOTH,
            22, 252, 530, 18, hWnd, (HMENU)ID_PROGRESS_INST, NULL, NULL);
        SendMessageW(hProgress, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        SendMessageW(hProgress, PBM_SETBARCOLOR, 0, CLR_ACCENT);
        SendMessageW(hProgress, PBM_SETBKCOLOR, 0, CLR_BORDER);

        hLblStatus = CreateWindowW(L"STATIC", L"Ready to install Middleout Lattice Studio.", WS_CHILD | WS_VISIBLE,
            22, 276, 530, 20, hWnd, (HMENU)ID_LBL_INST_STAT, NULL, NULL);

        hBtnInstall = CreateWindowW(L"BUTTON", L"Install", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
            340, 314, 102, 32, hWnd, (HMENU)ID_BTN_INSTALL, NULL, NULL);
        hBtnClose   = CreateWindowW(L"BUTTON", L"Cancel", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            450, 314, 102, 32, hWnd, (HMENU)ID_BTN_CLOSE, NULL, NULL);

        SendMessageW(lblSub, WM_SETFONT, (WPARAM)hFontSmall, TRUE);
        for (HWND h : { lblDir, hEditDir, hBtnBrowse, hChkDesktop, hChkStartMenu, hChkPath, hChkAssoc, hChkLaunch, hLblStatus, hBtnInstall, hBtnClose }) {
            SendMessageW(h, WM_SETFONT, (WPARAM)hFontMain, TRUE);
        }
        break;
    }
    case WM_CTLCOLORSTATIC:
        SetBkMode((HDC)wp, TRANSPARENT);
        SetTextColor((HDC)wp, CLR_TEXT);
        return (LRESULT)hBrushBg;
    case WM_CTLCOLOREDIT:
        SetBkColor((HDC)wp, CLR_CARD);
        SetTextColor((HDC)wp, CLR_TEXT);
        return (LRESULT)hBrushCard;
    case WM_CTLCOLORBTN:
        return (LRESULT)hBrushBg;
    case WM_ERASEBKGND: {
        RECT rc; GetClientRect(hWnd, &rc);
        FillRect((HDC)wp, &rc, hBrushBg);
        return 1;
    }
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hWnd, &ps);
        RECT rcTitle = { 22, 12, 550, 46 };
        SetBkMode(hdc, TRANSPARENT);
        HFONT old = (HFONT)SelectObject(hdc, hFontTitle);
        SetTextColor(hdc, CLR_ACCENT);
        DrawTextW(hdc, L"\u22C4 Middleout Lattice Setup Wizard", -1, &rcTitle, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
        SelectObject(hdc, old);
        HPEN pen = CreatePen(PS_SOLID, 1, CLR_BORDER);
        HPEN oldPen = (HPEN)SelectObject(hdc, pen);
        MoveToEx(hdc, 22, 74, NULL); LineTo(hdc, 552, 74);
        MoveToEx(hdc, 22, 304, NULL); LineTo(hdc, 552, 304);
        SelectObject(hdc, oldPen);
        DeleteObject(pen);
        EndPaint(hWnd, &ps);
        return 0;
    }
    case WM_COMMAND: {
        int id = LOWORD(wp);
        if (id == ID_BTN_BROWSE) {
            IFileDialog* pfd = NULL;
            if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, NULL, CLSCTX_INPROC_SERVER, IID_IFileOpenDialog, (void**)&pfd))) {
                DWORD opts = 0; pfd->GetOptions(&opts);
                pfd->SetOptions(opts | FOS_PICKFOLDERS);
                if (SUCCEEDED(pfd->Show(hWnd))) {
                    IShellItem* psi = NULL;
                    if (SUCCEEDED(pfd->GetResult(&psi))) {
                        LPWSTR psz = NULL;
                        if (SUCCEEDED(psi->GetDisplayName(SIGDN_FILESYSPATH, &psz))) {
                            std::wstring p(psz);
                            if (p.find(L"MiddleoutLattice") == std::wstring::npos) {
                                if (!p.empty() && p.back() != L'\\') p += L'\\';
                                p += L"MiddleoutLattice";
                            }
                            SetWindowTextW(hEditDir, p.c_str());
                            CoTaskMemFree(psz);
                        }
                        psi->Release();
                    }
                }
                pfd->Release();
            }
        } else if (id == ID_BTN_INSTALL) {
            if (g_done) {
                if (SendMessageW(hChkLaunch, BM_GETCHECK, 0, 0) == BST_CHECKED) {
                    std::wstring gui = GetWndText(hEditDir) + L"\\lattice_gui.exe";
                    ShellExecuteW(NULL, L"open", gui.c_str(), NULL, GetWndText(hEditDir).c_str(), SW_SHOWNORMAL);
                }
                DestroyWindow(hWnd);
                break;
            }
            if (g_installing) break;
            g_installing = true;
            EnableWindow(hBtnInstall, FALSE);
            EnableWindow(hBtnBrowse, FALSE);
            EnableWindow(hEditDir, FALSE);

            std::wstring dir = GetWndText(hEditDir);
            while (dir.size() > 3 && (dir.back() == L'\\' || dir.back() == L'/')) dir.pop_back();
            bool dsk = SendMessageW(hChkDesktop, BM_GETCHECK, 0, 0) == BST_CHECKED;
            bool sm  = SendMessageW(hChkStartMenu, BM_GETCHECK, 0, 0) == BST_CHECKED;
            bool pth = SendMessageW(hChkPath, BM_GETCHECK, 0, 0) == BST_CHECKED;
            bool asc = SendMessageW(hChkAssoc, BM_GETCHECK, 0, 0) == BST_CHECKED;

            std::thread([=]() {
                CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
                std::wstring err;
                bool ok = RunInstall(dir, dsk, sm, pth, asc, err);
                CoUninitialize();
                PostMessageW(hWnd, WM_USER + 10, ok ? 1 : 0, reinterpret_cast<LPARAM>(new std::wstring(err)));
            }).detach();
        } else if (id == ID_BTN_CLOSE) {
            DestroyWindow(hWnd);
        }
        break;
    }
    case WM_USER + 10: {
        g_installing = false;
        std::wstring* err = reinterpret_cast<std::wstring*>(lp);
        if (wp == 1) {
            g_done = true;
            SetWindowTextW(hBtnInstall, L"Finish");
            EnableWindow(hBtnInstall, TRUE);
            SetWindowTextW(hBtnClose, L"Close");
        } else {
            EnableWindow(hBtnInstall, TRUE);
            EnableWindow(hBtnBrowse, TRUE);
            EnableWindow(hEditDir, TRUE);
            MessageBoxW(hWnd, err ? err->c_str() : L"Installation failed.", L"Setup Error", MB_ICONERROR);
        }
        delete err;
        break;
    }
    case WM_DESTROY:
        DeleteObject(hBrushBg); DeleteObject(hBrushCard);
        DeleteObject(hFontMain); DeleteObject(hFontTitle); DeleteObject(hFontSmall);
        PostQuitMessage(0);
        break;
    default:
        return DefWindowProcW(hWnd, msg, wp, lp);
    }
    return 0;
}

int APIENTRY WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int nShow) {
    CoInitializeEx(NULL, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    // Silent mode support: MiddleoutLattice_Setup.exe /S /D=C:\Path
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    bool silent = false;
    std::wstring silentDir;
    for (int i = 1; i < argc; ++i) {
        std::wstring arg = argv[i];
        if (_wcsicmp(arg.c_str(), L"/S") == 0) silent = true;
        else if (arg.size() > 3 && _wcsnicmp(arg.c_str(), L"/D=", 3) == 0) silentDir = arg.substr(3);
    }
    if (argv) LocalFree(argv);

    if (silent) {
        if (silentDir.empty()) {
            wchar_t localApp[MAX_PATH] = {0};
            SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, localApp);
            silentDir = std::wstring(localApp) + L"\\MiddleoutLattice";
        }
        std::wstring err;
        bool ok = RunInstall(silentDir, false, false, false, false, err);
        CoUninitialize();
        return ok ? 0 : 1;
    }

    INITCOMMONCONTROLSEX icex = { sizeof(icex), ICC_PROGRESS_CLASS | ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icex);

    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hIcon = LoadIconW(hInst, MAKEINTRESOURCEW(IDI_SETUP_ICON));
    if (!wc.hIcon) wc.hIcon = LoadIconW(NULL, (LPCWSTR)IDI_APPLICATION);
    wc.hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(CLR_BG);
    wc.lpszClassName = L"LatticeSetupWnd";
    wc.hIconSm = wc.hIcon;
    RegisterClassExW(&wc);

    RECT rc = { 0, 0, 574, 366 };
    AdjustWindowRect(&rc, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, FALSE);
    hMainWnd = CreateWindowExW(0, L"LatticeSetupWnd", L"Middleout Lattice Studio - Setup",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
        NULL, NULL, hInst, NULL);
    if (!hMainWnd) return 1;

    ShowWindow(hMainWnd, nShow);
    UpdateWindow(hMainWnd);
    MSG m;
    while (GetMessageW(&m, NULL, 0, 0)) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    CoUninitialize();
    return static_cast<int>(m.wParam);
}
