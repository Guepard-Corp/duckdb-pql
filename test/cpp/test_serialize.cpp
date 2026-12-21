#include "pql/pql.hpp"
#include "pql/serialize.hpp"
#include <cstdio>
#include <random>
using namespace pql;
static const double DAY = 86400.0 * 1e6;

static Column MakeCol(const char *name, ColType t, size_t n) {
	Column c;
	c.name = name;
	c.type = t;
	c.num.assign(n, 0.0);
	c.code.assign(n, 0u);
	c.valid.assign(n, 1);
	return c;
}

static Database MakeDb(uint32_t seed, size_t n_users = 400) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> U(0, 1);
	static const char *plans[] = {"basic", "premium", "trial"};
	Database db;
	Frame users;
	users.name = "users";
	Column uid = MakeCol("id", ColType::INT64, n_users);
	Column uts = MakeCol("ts", ColType::TIMESTAMP, n_users);
	Column ten = MakeCol("tenure", ColType::DOUBLE, n_users);
	Column plan = MakeCol("plan", ColType::CATEGORY, n_users);
	Column churn = MakeCol("churned", ColType::BOOL, n_users);
	std::vector<double> rate(n_users), anchor(n_users);
	for (size_t i = 0; i < n_users; i++) {
		uid.num[i] = double(i);
		anchor[i] = (500.0 + U(rng) * 500.0) * DAY;
		uts.num[i] = anchor[i];
		rate[i] = U(rng);
		ten.num[i] = 100.0 + U(rng) * 900.0;
		plan.code[i] = plan.dict.Intern(plans[i % 3]);
		churn.num[i] = (rate[i] < 0.4) != (i % 3 == 2) ? 1.0 : 0.0;
	}
	users.columns = {uid, uts, ten, plan, churn};
	users.nrows = n_users;

	std::vector<double> e_uid, e_ts, e_amt;
	for (size_t i = 0; i < n_users; i++) {
		const int n_past = int(rate[i] * 25.0);
		for (int k = 0; k < n_past; k++) {
			e_uid.push_back(double(i));
			e_ts.push_back(anchor[i] - U(rng) * 300.0 * DAY);
			e_amt.push_back(10.0 + U(rng) * 5.0);
		}
		if (U(rng) < rate[i]) {
			e_uid.push_back(double(i));
			e_ts.push_back(anchor[i] + (1.0 + U(rng) * 25.0) * DAY);
			e_amt.push_back(10.0 + U(rng) * 5.0);
		}
	}
	const size_t ne = e_uid.size();
	Frame ev;
	ev.name = "events";
	Column ei = MakeCol("id", ColType::INT64, ne);
	Column eu = MakeCol("user_id", ColType::INT64, ne);
	Column et = MakeCol("ts", ColType::TIMESTAMP, ne);
	Column ea = MakeCol("amount", ColType::DOUBLE, ne);
	for (size_t i = 0; i < ne; i++) {
		ei.num[i] = double(i);
		eu.num[i] = e_uid[i];
		et.num[i] = e_ts[i];
		ea.num[i] = e_amt[i];
	}
	ev.columns = {ei, eu, et, ea};
	ev.nrows = ne;

	db.tables.push_back(users);
	db.tables.push_back(ev);
	db.fks.push_back({"events", "user_id", "users", "id"});
	db.BuildLinks({});
	return db;
}

static bool SameBits(double a, double b) {
	return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static int RoundTrip(const char *label, const char *train, const char *predict, bool resolve_split) {
	Database db = MakeDb(11);
	Statement st = Parse(train);
	if (resolve_split) {
		st.split.validate_from.kind = Literal::Kind::NUMBER;
		st.split.validate_from.number = 800.0 * DAY;
		st.split.test_from.kind = Literal::Kind::NUMBER;
		st.split.test_from.number = 900.0 * DAY;
	}
	Model m;
	m.name = st.model;
	TrainModel(db, st, m);
	m.table_schemas = {{"users", "main"}, {"events", "main"}};
	const std::string bytes = SerializeModel(m);
	const Model back = DeserializeModel(bytes);
	int fails = 0;
	if (SerializeModel(back) != bytes) {
		printf("   FAIL %s: re-serialized bytes differ\n", label);
		fails++;
	}
	if (back.spec_stmt.ToString() != m.spec_stmt.ToString()) {
		printf("   FAIL %s: statement differs\n", label);
		fails++;
	}
	if (resolve_split && back.spec_stmt.split.validate_from.number != 800.0 * DAY) {
		printf("   FAIL %s: resolved SPLIT literal lost\n", label);
		fails++;
	}
	const Statement ps = Parse(predict);
	const auto a = RunPredict(db, m, ps);
	const auto b = RunPredict(db, back, ps);
	size_t diff = a.size() == b.size() ? 0 : 1;
	for (size_t i = 0; i < a.size() && i < b.size(); i++) {
		if (a[i].entity_row != b[i].entity_row || !SameBits(a[i].anchor, b[i].anchor) ||
		    !SameBits(a[i].value, b[i].value)) {
			diff++;
		}
	}
	if (diff) {
		printf("   FAIL %s: %zu predictions differ after the round trip\n", label, diff);
		fails++;
	}
	printf("   %s: %zu bytes, %zu predictions, %s\n", label, bytes.size(), a.size(), diff ? "DIFFER" : "identical");
	return fails;
}

int main() {
	int fails = 0;
	printf("== round trip: predictions bit-identical after serialize/deserialize\n");
	fails += RoundTrip("mlp forecast",
	                   "TRAIN MODEL f PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 20)",
	                   "PREDICT EXISTS(events) FOR users USING MODEL f", false);
	fails += RoundTrip("mlp sum with split",
	                   "TRAIN MODEL s PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS "
	                   "SPLIT TEMPORAL VALIDATE FROM '1972-03-11' TEST FROM '1972-06-19' OPTIONS (epochs = 10)",
	                   "PREDICT SUM(events.amount) FOR users WHERE plan = 'premium' USING MODEL s", true);
	fails += RoundTrip("mlp attribute",
	                   "TRAIN MODEL a PREDICT users.churned FOR users EXCLUDE (tenure) OPTIONS (epochs = 10)",
	                   "PREDICT users.churned FOR users USING MODEL a", false);
	fails += RoundTrip("sage one hop",
	                   "TRAIN MODEL g PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (epochs = 10, arch = 'sage')",
	                   "PREDICT EXISTS(events) FOR users USING MODEL g", false);
	fails += RoundTrip("sage two hops",
	                   "TRAIN MODEL g2 PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (epochs = 5, arch = 'sage', layers = 2)",
	                   "PREDICT COUNT(events) FOR users USING MODEL g2", false);

	fails += RoundTrip("gbt forecast",
	                   "TRAIN MODEL t PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'gbt', trees = 40)",
	                   "PREDICT EXISTS(events) FOR users USING MODEL t", false);
	fails += RoundTrip("gbt sum",
	                   "TRAIN MODEL ts PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'gbt', trees = 40)",
	                   "PREDICT SUM(events.amount) FOR users USING MODEL ts", false);
	fails += RoundTrip("auto with two networks",
	                   "TRAIN MODEL b PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'auto', epochs = 10, trees = 40, ensemble = 2)",
	                   "PREDICT EXISTS(events) FOR users USING MODEL b", false);
	fails += RoundTrip("auto count with ladder and refit",
	                   "TRAIN MODEL l PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'auto', epochs = 10, trees = 40, ladder = 1, refit = 1)",
	                   "PREDICT COUNT(events) FOR users USING MODEL l", false);
	fails += RoundTrip("label history by a shared text value",
	                   "TRAIN MODEL h PREDICT users.churned FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'gbt', trees = 40)",
	                   "PREDICT users.churned FOR users USING MODEL h", false);

	printf("== corrupt artifacts are refused\n");
	{
		Database db = MakeDb(3, 120);
		Statement st = Parse("TRAIN MODEL c PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 2)");
		Model m;
		m.name = "c";
		TrainModel(db, st, m);
		const std::string bytes = SerializeModel(m);
		int refused = 0;
		const std::string cases[] = {bytes.substr(0, bytes.size() / 2), bytes + "x", std::string("XXXX") + bytes.substr(4),
		                             std::string()};
		for (const auto &c : cases) {
			try {
				DeserializeModel(c);
			} catch (const std::exception &) {
				refused++;
			}
		}
		if (refused != 4) {
			printf("   FAIL: %d of 4 corrupt artifacts refused\n", refused);
			fails++;
		} else {
			printf("   4 of 4 refused\n");
		}
	}
	printf(fails ? "%d failed\n" : "all serialize tests passed\n", fails);
	return fails ? 1 : 0;
}
