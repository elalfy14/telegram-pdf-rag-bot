' يشغّل البوت في الخلفية من غير نافذة. لإيقافه: Task Manager > python.exe > End task
CreateObject("Wscript.Shell").Run "cmd /c """ & CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName) & "\start.bat""", 0, False
