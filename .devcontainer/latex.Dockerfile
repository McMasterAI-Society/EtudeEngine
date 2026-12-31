# latest medium to include all packages required by ACL
FROM texlive/texlive:latest-medium

# reqirements not in latest-medium
RUN tlmgr install latexmk inconsolata upquote mwe