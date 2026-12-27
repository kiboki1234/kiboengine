// KiboEngine.exe: abre la aplicación con el Python que viene en la instalación y, mientras se prepara,
// muestra una ventana de carga. El programa le cambia el texto (WM_SETTEXT) y la cierra (WM_CLOSE).
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <wchar.h>

static wchar_t said[200] = L"Abriendo";
static HANDLE program;
static HFONT big, small_;
static HICON icon;
static int dpi = 96;
static DWORD born;

static int px(int v) { return MulDiv(v, dpi, 96); }

static void fill(HDC dc, int x, int y, int w, int h, COLORREF color) {
    RECT r = {x, y, x + w, y + h};
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &r, brush);
    DeleteObject(brush);
}

static void paint(HWND box) {
    PAINTSTRUCT ps;
    RECT all;
    HDC screen = BeginPaint(box, &ps);
    GetClientRect(box, &all);
    // Se dibuja aparte y se copia de una vez, para que no parpadee.
    HDC dc = CreateCompatibleDC(screen);
    HBITMAP page = CreateCompatibleBitmap(screen, all.right, all.bottom);
    HGDIOBJ old = SelectObject(dc, page);
    fill(dc, 0, 0, all.right, all.bottom, RGB(30, 30, 30));
    DrawIconEx(dc, (all.right - px(64)) / 2, px(34), icon, px(64), px(64), 0, NULL, DI_NORMAL);
    SetBkMode(dc, TRANSPARENT);
    RECT line = {0, px(112), all.right, px(142)};
    SelectObject(dc, big);
    SetTextColor(dc, RGB(236, 236, 236));
    DrawTextW(dc, L"KiboEngine", -1, &line, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    line.top = px(144), line.bottom = px(168);
    SelectObject(dc, small_);
    SetTextColor(dc, RGB(168, 168, 168));
    DrawTextW(dc, said, -1, &line, DT_CENTER | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);
    int wide = px(180), part = px(64), left = (all.right - wide) / 2, top = px(190);
    int turn = (int)((GetTickCount() - born) % 2400);
    double at = turn < 1200 ? turn / 1200.0 : (2400 - turn) / 1200.0;
    at = at * at * (3 - 2 * at);
    fill(dc, left, top, wide, px(3), RGB(48, 48, 48));
    fill(dc, left + (int)(at * (wide - part)), top, part, px(3), RGB(255, 176, 59));
    BitBlt(screen, 0, 0, all.right, all.bottom, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(page);
    DeleteDC(dc);
    EndPaint(box, &ps);
}

static LRESULT CALLBACK handle(HWND box, UINT what, WPARAM w, LPARAM l) {
    switch (what) {
    case WM_SETTEXT:
        if (l) {
            wcsncpy(said, (const wchar_t *)l, 199);
            InvalidateRect(box, NULL, FALSE);
        }
        return TRUE;
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT:
        paint(box);
        return 0;
    case WM_TIMER:
        // Si el programa termina o algo se atasca, la ventana no se queda abierta.
        if (WaitForSingleObject(program, 0) == WAIT_OBJECT_0 || GetTickCount() - born > 120000) DestroyWindow(box);
        else InvalidateRect(box, NULL, FALSE);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(box, what, w, l);
}

static HWND loading(HINSTANCE me) {
    SetProcessDPIAware();
    HDC screen = GetDC(NULL);
    dpi = GetDeviceCaps(screen, LOGPIXELSX);
    ReleaseDC(NULL, screen);
    born = GetTickCount();
    icon = LoadImageW(me, MAKEINTRESOURCEW(1), IMAGE_ICON, px(64), px(64), 0);
    big = CreateFontW(-px(20), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    small_ = CreateFontW(-px(14), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    WNDCLASSW kind = {.lpfnWndProc = handle, .hInstance = me, .hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_APPSTARTING), .hIcon = icon, .lpszClassName = L"KiboCarga"};
    RegisterClassW(&kind);
    int w = px(380), h = px(224);
    HWND box = CreateWindowExW(0, L"KiboCarga", L"KiboEngine", WS_POPUP, (GetSystemMetrics(SM_CXSCREEN) - w) / 2, (GetSystemMetrics(SM_CYSCREEN) - h) / 2, w, h, NULL, NULL, me, NULL);
    if (!box) return NULL;
    // Esquinas redondeadas en Windows 11. En las versiones anteriores no hace nada.
    HMODULE dwm = LoadLibraryW(L"dwmapi.dll");
    typedef HRESULT(WINAPI * Attribute)(HWND, DWORD, LPCVOID, DWORD);
    Attribute set = dwm ? (Attribute)(void *)GetProcAddress(dwm, "DwmSetWindowAttribute") : NULL;
    int round = 2;
    if (set) set(box, 33, &round, sizeof round);
    wcscpy(said, L"Abriendo");
    ShowWindow(box, SW_SHOW);
    UpdateWindow(box);
    return box;
}

int WINAPI wWinMain(HINSTANCE me, HINSTANCE b, PWSTR args, int show) {
    static wchar_t folder[32768], line[32768], work[32768];
    DWORD n = GetModuleFileNameW(NULL, folder, 32768);
    while (n && folder[n - 1] != L'\\') n--;
    if (n) folder[n - 1] = 0;
    // El Python de otra instalación no debe mezclarse con este.
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"KIBO_INSTALL", folder);
    HWND box = args && wcsstr(args, L"--servidor") ? NULL : loading(me);
    if (box) {
        swprintf(line, 64, L"%llu", (unsigned long long)(ULONG_PTR)box);
        SetEnvironmentVariableW(L"KIBO_CARGA", line);
    }
    swprintf(line, 32768, L"\"%ls\\python\\pythonw.exe\" -m kiboengine.app %ls", folder, args ? args : L"");
    swprintf(work, 32768, L"%ls\\python", folder);
    STARTUPINFOW start = {.cb = sizeof start};
    PROCESS_INFORMATION made;
    if (!CreateProcessW(NULL, line, NULL, NULL, FALSE, 0, NULL, work, &start, &made)) {
        if (box) DestroyWindow(box);
        MessageBoxW(NULL, L"Falta parte de la instalación. Vuelve a instalar KiboEngine.", L"KiboEngine", MB_ICONERROR);
        return 1;
    }
    AllowSetForegroundWindow(ASFW_ANY);  // la ventana de la aplicación debe quedar delante
    CloseHandle(made.hThread);
    program = made.hProcess;
    if (box) {
        SetTimer(box, 1, 30, NULL);
        MSG m;
        while (GetMessageW(&m, NULL, 0, 0) > 0) {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
    }
    CloseHandle(program);
    return 0;
}
