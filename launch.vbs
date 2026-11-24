' U1 Scan Studio launcher (Start menu / desktop shortcut): the first start sets up Python and the packages in a
' console window (setup.bat), later starts open the app straight away. Started through Explorer by the installer:
' processes started by the installer itself cannot create the folder links uv needs (Windows error 448).
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
d = fso.GetParentFolderName(WScript.ScriptFullName)
py = d & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(py) Or fso.FileExists(d & "\.tools\setup_pending") Then
  sh.Run "cmd /c """"" & d & "\setup.bat"" -NoShortcut""", 1, True
End If
If fso.FileExists(py) Then
  ' style 1, not 0: pythonw has no console, and a hidden start (0) also hides the app's own window
  sh.CurrentDirectory = d
  sh.Run """" & py & """ """ & d & "\app\desktop.py""", 1, False
Else
  MsgBox "Setup did not finish. Log: " & d & "\.tools\setup.log", 48, "U1 Scan Studio"
End If
