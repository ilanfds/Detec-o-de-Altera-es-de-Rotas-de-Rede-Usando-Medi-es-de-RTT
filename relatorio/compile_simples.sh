#!/bin/bash
# Script para compilar relatório SIMPLIFICADO

echo "======================================"
echo "Compilando Relatório Simplificado"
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
echo "[1/3] Limpando arquivos auxiliares..."
rm -f *.aux *.log *.out *.toc

# Compilação
echo ""
echo "[2/3] Compilando (2 passagens)..."
pdflatex -interaction=nonstopmode relatorio_simplificado.tex > /dev/null
if [ $? -ne 0 ]; then
    echo "ERRO! Veja relatorio_simplificado.log"
    exit 1
fi

pdflatex -interaction=nonstopmode relatorio_simplificado.tex > /dev/null

# Verifica resultado
if [ -f "relatorio_simplificado.pdf" ]; then
    echo ""
    echo "[3/3] Limpando arquivos temporários..."
    rm -f *.aux *.log *.out *.toc

    echo ""
    echo "======================================"
    echo "✅ Compilação concluída!"
    echo "======================================"
    echo ""
    echo "Arquivo: relatorio_simplificado.pdf"
    echo "Tamanho: $(du -h relatorio_simplificado.pdf | cut -f1)"
    echo ""
    echo "Para visualizar:"
    echo "  xdg-open relatorio_simplificado.pdf"
    echo ""
else
    echo "❌ ERRO: PDF não gerado!"
    exit 1
fi
