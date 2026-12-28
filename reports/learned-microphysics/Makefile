# Report and slides on data-driven microphysics, from the results of a campaign.
#
#   make                 both PDFs in build/, from DATA (written by python -m workflows.report.collect)
#   make placeholder     both from made-up results, to check the layout; everything is stamped PLACEHOLDER
#   make check           undefined references, unknown names, tables that are too wide
#   make final           the same, and nothing left to write, made-up or incomplete
#   make clean
#
# Needs LaTeX with latexmk and beamer, and Python with numpy, matplotlib, h5py and PyYAML. No Firedrake.
ROOT := $(abspath ../..)
CAMPAIGN := workflows/campaigns/learned-microphysics/campaign.cfg
DATA ?= $(ROOT)/runs/campaigns/learned-microphysics/report/data
# the penalized black box that figures F9-F12 show; set it after the review of the first seed
BEST ?= e5/blackbox-trajectory-1
# of made-up results: seeds and, if not empty, the experiments
SEEDS ?= 0 1 2
ONLY ?=
PYTHON ?= python3

MADE_UP := $(CURDIR)/build/made-up
SCRIPTS := $(wildcard $(ROOT)/workflows/report/*.py)
SOURCES := $(wildcard *.tex sections/*.tex) refs.bib
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build

.PHONY: all report slides placeholder check final clean FORCE
.DELETE_ON_ERROR:

all: report slides
report: build/report.pdf
slides: build/slides.pdf

build/%.pdf: %.tex $(SOURCES) generated/done
	@mkdir -p build
	$(LATEXMK) $<

# changes when the figures are to be made from other data
generated/source: FORCE
	@mkdir -p generated
	@echo "$(DATA) $(BEST)" | cmp -s - $@ || echo "$(DATA) $(BEST)" > $@

# old figures and tables go first, so that nothing of an earlier campaign can stay behind
generated/done: generated/source $(DATA)/jobs.csv $(SCRIPTS)
	rm -rf generated/figures generated/slides generated/tables
	cd $(ROOT) && $(PYTHON) -m workflows.report.tables $(DATA) $(CURDIR)/generated/tables
	cd $(ROOT) && $(PYTHON) -m workflows.report.figures $(DATA) $(CURDIR)/generated/figures --best $(BEST)
	cd $(ROOT) && $(PYTHON) -m workflows.report.figures $(DATA) $(CURDIR)/generated/slides --best $(BEST) --context slides
	touch $@

$(DATA)/jobs.csv:
	@echo "There are no results in $(DATA)."
	@echo "Collect them with: python -m workflows.report.collect $(CAMPAIGN)"
	@echo "or use made-up ones: make placeholder"
	@exit 1

placeholder:
	rm -rf $(MADE_UP)
	cd $(ROOT) && $(PYTHON) -m workflows.report.placeholder $(CAMPAIGN) --output-root $(MADE_UP) --seeds $(SEEDS) $(if $(ONLY),--only $(ONLY))
	cd $(ROOT) && $(PYTHON) -m workflows.report.collect $(CAMPAIGN) --output-root $(MADE_UP) --seeds $(SEEDS) $(if $(ONLY),--only $(ONLY))
	$(MAKE) all DATA=$(MADE_UP)/learned-microphysics/report/data

check:
	cd $(ROOT) && $(PYTHON) -m workflows.report.check $(CURDIR)

final:
	cd $(ROOT) && $(PYTHON) -m workflows.report.check $(CURDIR) --final

clean:
	rm -rf build generated
