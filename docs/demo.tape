# Terminal demo for the README. Regenerate with: vhs docs/demo.tape
# Needs a local pgvector with a table "trec_covid" (see docs/validation.md).
Output docs/demo.gif
Set Shell zsh
Set FontSize 15
Set Width 1180
Set Height 900
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "export PGPASSWORD=pg PS1='$ ' && alias pgshrink='uv run -q pgshrink' && clear"
Enter
Show

Type "pgshrink analyze postgresql://postgres@localhost:55432/postgres --table trec_covid --column embedding"
Sleep 600ms
Enter
Sleep 10s
