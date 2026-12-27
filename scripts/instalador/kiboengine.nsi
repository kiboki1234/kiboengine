; Instalador de KiboEngine. Se instala para el usuario actual, sin permisos de administrador.
Unicode true
!include MUI2.nsh
!include LogicLib.nsh
!include x64.nsh
!include WinVer.nsh
!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\KiboEngine"

Name "KiboEngine"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\KiboEngine"
InstallDirRegKey HKCU "Software\KiboTech\KiboEngine" "Programa"
SetCompressor /SOLID lzma
SetCompressorDictSize 64
BrandingText "KiboTech"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=0 "ProductName" "KiboEngine"
VIAddVersionKey /LANG=0 "CompanyName" "KiboTech"
VIAddVersionKey /LANG=0 "FileDescription" "Instalador de KiboEngine"
VIAddVersionKey /LANG=0 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=0 "LegalCopyright" "KiboTech"

Var Data
!define MUI_ICON "${STAGE}\icono-${VERSION}.ico"
!define MUI_UNICON "${STAGE}\icono-${VERSION}.ico"
!define MUI_ABORTWARNING

!define MUI_WELCOMEPAGE_TITLE "Instalar KiboEngine"
!define MUI_WELCOMEPAGE_TEXT "KiboEngine ejecuta modelos de IA grandes en este PC: conversación, vídeo y 3D.$\r$\n$\r$\nIncluye todo lo que necesita para conversar. Los modelos se eligen y se descargan después, desde la aplicación.$\r$\n$\r$\nRequiere Windows 10 u 11 de 64 bits y 8 GB de RAM."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!define MUI_PAGE_HEADER_TEXT "Carpeta de modelos"
!define MUI_PAGE_HEADER_SUBTEXT "Dónde guardar los modelos, los vídeos y las conversaciones."
!define MUI_DIRECTORYPAGE_TEXT_TOP "Elige el disco más rápido y con más espacio, mejor un SSD. Un modelo grande ocupa de 14 a 75 GB.$\r$\n$\r$\nSi ya tienes una carpeta de KiboEngine con modelos, elígela y se reconocerán."
!define MUI_DIRECTORYPAGE_TEXT_DESTINATION "Carpeta de modelos"
!define MUI_DIRECTORYPAGE_VARIABLE $Data
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\KiboEngine.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Abrir KiboEngine"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SpanishInternational"

; Si la aplicación está abierta, sus archivos no se pueden cambiar.
!macro CLOSED un
Function ${un}WaitClosed
  again:
  ${If} ${FileExists} "$INSTDIR\python\python312.dll"
    ClearErrors
    FileOpen $0 "$INSTDIR\python\python312.dll" a
    ${If} ${Errors}
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "KiboEngine está abierto. Ciérralo desde Este PC, con «Cerrar KiboEngine del todo», y pulsa Reintentar." /SD IDCANCEL IDRETRY again
      Abort
    ${EndIf}
    FileClose $0
  ${EndIf}
FunctionEnd
!macroend
!insertmacro CLOSED ""
!insertmacro CLOSED "un."

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "KiboEngine necesita Windows de 64 bits." /SD IDOK
    Abort
  ${EndIf}
  ${IfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "KiboEngine necesita Windows 10 u 11." /SD IDOK
    Abort
  ${EndIf}
  System::Call 'kernel32::IsProcessorFeaturePresent(i 40) i .r0'
  ${If} $0 = 0
    MessageBox MB_ICONSTOP "Este procesador no tiene AVX2, que el motor necesita para funcionar." /SD IDOK
    Abort
  ${EndIf}
  ReadRegStr $Data HKCU "Software\KiboTech\KiboEngine" "Datos"
  ${If} $Data == ""
    StrCpy $Data "$PROFILE\KiboEngine"
  ${EndIf}
FunctionEnd

Section "KiboEngine"
  Call WaitClosed
  SetOutPath "$INSTDIR"
  ; Al actualizar se cambia el motor y se conserva el componente de vídeo ya descargado.
  RMDir /r "$INSTDIR\python\Lib\site-packages\kiboengine"
  Delete "$INSTDIR\icono*.ico"
  File /r "${STAGE}\*.*"
  CreateDirectory "$Data"
  FileOpen $0 "$INSTDIR\carpeta.txt" w
  FileWriteUTF16LE /BOM $0 "$Data$\r$\n"
  FileClose $0
  WriteUninstaller "$INSTDIR\Desinstalar.exe"
  CreateShortcut "$SMPROGRAMS\KiboEngine.lnk" "$INSTDIR\KiboEngine.exe" "" "$INSTDIR\icono-${VERSION}.ico"
  CreateShortcut "$DESKTOP\KiboEngine.lnk" "$INSTDIR\KiboEngine.exe" "" "$INSTDIR\icono-${VERSION}.ico"
  WriteRegStr HKCU "Software\KiboTech\KiboEngine" "Programa" "$INSTDIR"
  WriteRegStr HKCU "Software\KiboTech\KiboEngine" "Datos" "$Data"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "KiboEngine"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "Publisher" "KiboTech"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\icono-${VERSION}.ico"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\Desinstalar.exe"'
  WriteRegStr HKCU "${UNINST}" "QuietUninstallString" '"$INSTDIR\Desinstalar.exe" /S'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
  WriteRegDWORD HKCU "${UNINST}" "EstimatedSize" ${KB}
  ; Windows guarda los iconos según su ruta: el nombre cambia en cada versión y aquí se le pide que los relea.
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0x1000, p 0, p 0)'
SectionEnd

Section "Uninstall"
  Call un.WaitClosed
  ReadRegStr $Data HKCU "Software\KiboTech\KiboEngine" "Datos"
  ; Solo lo que puso el instalador. La carpeta de modelos y creaciones no se toca nunca.
  ; La copia parcial en otro disco la hizo el programa y sin él no sirve para nada.
  nsExec::Exec '"$INSTDIR\python\python.exe" -m kiboengine.core.twin --quitar'
  RMDir /r "$INSTDIR\python"
  Delete "$INSTDIR\KiboEngine.exe"
  Delete "$INSTDIR\icono*.ico"
  Delete "$INSTDIR\AVISOS.txt"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\NOTICE.txt"
  Delete "$INSTDIR\carpeta.txt"
  Delete "$INSTDIR\Desinstalar.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\KiboEngine.lnk"
  Delete "$DESKTOP\KiboEngine.lnk"
  DeleteRegKey HKCU "${UNINST}"
  DeleteRegKey HKCU "Software\KiboTech\KiboEngine"
  MessageBox MB_OK|MB_ICONINFORMATION "KiboEngine se ha desinstalado.$\r$\n$\r$\nTus modelos, vídeos y conversaciones siguen en:$\r$\n$Data" /SD IDOK
SectionEnd
