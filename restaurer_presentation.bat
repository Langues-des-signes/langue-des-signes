@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Remet les modèles et le calibrage sauvegardés pour la présentation (dossier modeles_presentation).
if not exist "modeles_presentation\" (
    echo Aucune sauvegarde : le dossier modeles_presentation n'existe pas.
    pause
    exit /b 1
)
copy /Y "modeles_presentation\*.*" "modeles\" >nul
if exist "modeles\cnn_choisi.txt" if not exist "modeles_presentation\cnn_choisi.txt" del "modeles\cnn_choisi.txt"
if exist "modeles\peau.json" if not exist "modeles_presentation\peau.json" del "modeles\peau.json"
echo Modeles de la presentation remis en place. Relancez l'appli avec lancer.bat.
pause
