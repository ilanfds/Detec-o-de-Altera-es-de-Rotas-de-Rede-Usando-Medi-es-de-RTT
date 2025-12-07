# Makefile para compilar relatório LaTeX

# Variáveis
TEX = pdflatex
BIBTEX = bibtex
TARGET = relatorio
SOURCE = $(TARGET).tex

# Alvo principal
all: $(TARGET).pdf

# Compilação completa (com bibliografia)
$(TARGET).pdf: $(SOURCE)
	$(TEX) $(SOURCE)
	$(TEX) $(SOURCE)
	$(TEX) $(SOURCE)

# Compilação rápida (sem bibliografia)
quick: $(SOURCE)
	$(TEX) $(SOURCE)

# Limpeza de arquivos auxiliares
clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.lot *.lof

# Limpeza completa (incluindo PDF)
cleanall: clean
	rm -f $(TARGET).pdf

# Visualizar PDF
view: $(TARGET).pdf
	xdg-open $(TARGET).pdf || open $(TARGET).pdf || start $(TARGET).pdf

# Compilação contínua (recompila ao salvar)
watch:
	while true; do \
		inotifywait -e modify $(SOURCE); \
		make quick; \
	done

# Ajuda
help:
	@echo "Alvos disponíveis:"
	@echo "  all      - Compilação completa (3 passagens)"
	@echo "  quick    - Compilação rápida (1 passagem)"
	@echo "  clean    - Remove arquivos auxiliares"
	@echo "  cleanall - Remove tudo (incluindo PDF)"
	@echo "  view     - Abre o PDF gerado"
	@echo "  watch    - Recompila automaticamente ao salvar"
	@echo "  help     - Mostra esta ajuda"

.PHONY: all quick clean cleanall view watch help
