@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Sauvegarde les modèles et le calibrage actuels dans modeles_presentation (remplace l'ancienne sauvegarde).
if not exist "modeles_presentation\" mkdir "modeles_presentation"
del /Q "modeles_presentation\*.*" >nul 2>&1
copy /Y "modeles\*.*" "modeles_presentation\" >nul
echo Etat actuel sauvegarde dans modeles_presentation.
echo Pour le remettre plus tard : double-clic sur restaurer_presentation.bat
pause
