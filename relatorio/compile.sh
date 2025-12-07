#!/bin/bash
# Script para compilar relatório LaTeX

echo "======================================"
echo "Compilando Relatório LaTeX"
echo "======================================"

# Verifica se pdflatex está instalado
if ! command -v pdflatex &> /dev/null; then
    echo "ERRO: pdflatex não encontrado!"
    echo "Instale LaTeX primeiro:"
    echo "  Ubuntu/Debian: sudo apt-get install texlive-full"
    echo "  macOS: brew install --cask mactex"
    exit 1
fi

# Limpa arquivos antigos
echo ""
echo "[1/4] Limpando arquivos auxiliares..."
rm -f *.aux *.log *.out *.toc *.bbl *.blg *.lot *.lof

# Primeira compilação
echo ""
echo "[2/4] Primeira compilação..."
pdflatex -interaction=nonstopmode relatorio.tex > /dev/null
if [ $? -ne 0 ]; then
    echo "ERRO na primeira compilação! Veja relatorio.log"
    exit 1
fi

# Segunda compilação (resolve referências)
echo ""
echo "[3/4] Segunda compilação (resolvendo referências)..."
pdflatex -interaction=nonstopmode relatorio.tex > /dev/null

# Terceira compilação (finaliza)
echo ""
echo "[4/4] Terceira compilação (finalizando)..."
pdflatex -interaction=nonstopmode relatorio.tex > /dev/null

# Verifica se PDF foi gerado
if [ -f "relatorio.pdf" ]; then
    echo ""
    echo "======================================"
    echo "✅ Compilação concluída com sucesso!"
    echo "======================================"
    echo ""
    echo "Arquivo gerado: relatorio.pdf"
    echo "Tamanho: $(du -h relatorio.pdf | cut -f1)"
    echo "Páginas: $(pdfinfo relatorio.pdf 2>/dev/null | grep Pages | awk '{print $2}')"
    echo ""
    echo "Para visualizar:"
    echo "  xdg-open relatorio.pdf  # Linux"
    echo "  open relatorio.pdf      # macOS"
    echo ""
else
    echo ""
    echo "======================================"
    echo "❌ ERRO: PDF não foi gerado!"
    echo "======================================"
    echo ""
    echo "Verifique erros em: relatorio.log"
    exit 1
fi

# Limpa arquivos auxiliares (opcional)
read -p "Limpar arquivos auxiliares? (s/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Ss]$ ]]; then
    rm -f *.aux *.log *.out *.toc *.bbl *.blg *.lot *.lof
    echo "Arquivos auxiliares removidos."
fi
