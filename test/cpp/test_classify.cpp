#include "pql/classify.hpp"
#include <cstdio>
#include <fstream>

static std::string Unescape(const std::string &s) {
	std::string o;
	for (size_t i = 0; i < s.size(); i++) {
		if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
			o.push_back('\n');
			i++;
		} else {
			o.push_back(s[i]);
		}
	}
	return o;
}

int main(int argc, char **argv) {
	const char *path = argc > 1 ? argv[1] : "test/corpus/is_pql_statement.tsv";
	std::ifstream in(path);
	if (!in) {
		printf("cannot open %s\n", path);
		return 1;
	}
	std::string line;
	int n = 0, fails = 0;
	while (std::getline(in, line)) {
		const size_t tab = line.find('\t');
		if (tab == std::string::npos) {
			continue;
		}
		const bool expect = line[0] == '1';
		const std::string text = Unescape(line.substr(tab + 1));
		n++;
		if (pql::IsPqlStatement(text) != expect) {
			printf("   FAIL: expected %d for [%s]\n", expect ? 1 : 0, text.c_str());
			fails++;
		}
	}
	printf("%d passed, %d failed\n", n - fails, fails);
	return fails ? 1 : 0;
}
