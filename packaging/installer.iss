; Inno Setup script for BreederLab (built by .github/workflows/windows-build.yml)
; Per-user install: no administrator rights needed (works on institute PCs).
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6F3B2C1E-8A4D-4E8B-9C1A-B7EEDA5A1A01}
AppName=BreederLab
AppVersion={#AppVersion}
AppVerName=BreederLab {#AppVersion}
AppPublisher=Wanwe Adarsh Ajay
DefaultDirName={localappdata}\Programs\BreederLab
DefaultGroupName=BreederLab
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=BreederLab-Setup-{#AppVersion}
SetupIconFile=breederlab.ico
UninstallDisplayIcon={app}\BreederLab.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\BreederLab\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\BreederLab"; Filename: "{app}\BreederLab.exe"
Name: "{group}\BreederLab (open in web browser)"; Filename: "{app}\BreederLab.exe"; Parameters: "--browser"
Name: "{group}\Uninstall BreederLab"; Filename: "{uninstallexe}"
Name: "{userdesktop}\BreederLab"; Filename: "{app}\BreederLab.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\BreederLab.exe"; Description: "Start BreederLab now"; Flags: nowait postinstall skipifsilent
