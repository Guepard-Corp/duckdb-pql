#pragma once

#include "pql/lang.hpp"

namespace pql {

inline std::string TrimSpace(const std::string &s) {
	size_t b = 0, e = s.size();
	while (b < e && std::isspace((unsigned char)s[b])) {
		b++;
	}
	while (e > b && std::isspace((unsigned char)s[e - 1])) {
		e--;
	}
	return s.substr(b, e - b);
}

inline std::string StripStatement(const std::string &query) {
	std::string text = TrimSpace(query);
	while (!text.empty() && text.back() == ';') {
		text.pop_back();
		text = TrimSpace(text);
	}
	return text;
}

inline bool IsPqlStatement(const std::string &query) {
	const std::string text = StripStatement(query);
	if (text.empty()) {
		return false;
	}
	std::string first;
	std::string second;
	try {
		auto tokens = Tokenize(text);
		if (!tokens.empty()) {
			first = tokens[0].upper;
		}
		if (tokens.size() > 1) {
			second = tokens[1].upper;
		}
	} catch (const ParseError &) {
		std::vector<std::string> words;
		std::string cur;
		for (size_t i = 0; i <= text.size() && words.size() < 2; i++) {
			const unsigned char c = i < text.size() ? (unsigned char)text[i] : ' ';
			if (std::isalnum(c) || c == '_') {
				cur.push_back((char)c);
			} else {
				if (!cur.empty()) {
					words.push_back(ToUpper(cur));
				}
				cur.clear();
				if (!std::isspace(c)) {
					break;
				}
			}
		}
		first = words.size() > 0 ? words[0] : std::string();
		second = words.size() > 1 ? words[1] : std::string();
	}
	return first == "TRAIN" || first == "PREDICT" || first == "OPTIMIZE" || first == "SAMPLE" ||
	       (first == "BACKTEST" && second == "MODEL") ||
	       (first == "EXPLAIN" && (second == "MODEL" || second == "OPTIMIZE")) || (first == "DROP" && second == "MODEL") ||
	       (first == "SHOW" && second == "MODELS");
}

} // namespace pql
