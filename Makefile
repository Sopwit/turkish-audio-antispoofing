.PHONY: help check compile test

PYTHON ?= python3

help:
	@printf '%s\n' \
		'Kullanılabilir komutlar:' \
		'  make check    Repo yapısını ve Python sözdizimini kontrol eder' \
		'  make compile  Python dosyalarını derleme kontrolünden geçirir' \
		'  make test     Yerel yol ve manifest akışlarını sınar'

check:
	$(PYTHON) scripts/check_repository.py

compile:
	$(PYTHON) -m compileall -q -x '(^|[/\\])\._' aasist-source scripts tests

test:
	$(PYTHON) -m unittest discover -s tests
