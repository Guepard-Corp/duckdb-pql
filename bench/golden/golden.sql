.read examples/tutorial.sql
TRAIN MODEL churn PREDICT customers.churned FOR customers;
PREDICT customers.churned FOR customers USING MODEL churn;
TRAIN MODEL reorder PREDICT EXISTS(orders) FOR customers AT last_seen HORIZON 30 DAYS OPTIONS (epochs = 60);
PREDICT EXISTS(orders) FOR customers USING MODEL reorder;
EXPLAIN MODEL reorder;
TRAIN MODEL refunds PREDICT EXISTS(orders WHERE orders.status = 'refunded') FOR customers AT last_seen HORIZON 60 DAYS;
TRAIN MODEL spend PREDICT SUM(orders.amount) FOR customers AT last_seen HORIZON 60 DAYS SPLIT TEMPORAL VALIDATE FROM '2025-08-01' TEST FROM '2025-09-15' OPTIONS (epochs = 60);
BACKTEST MODEL spend FROM '2025-09-15';
TRAIN MODEL spend_sage PREDICT SUM(orders.amount) FOR customers AT last_seen HORIZON 60 DAYS OPTIONS (epochs = 30, arch = 'sage', layers = 2);
PREDICT SUM(orders.amount) FOR customers USING MODEL spend_sage;
PREDICT EXISTS(orders) FOR customers AT '2025-10-01' USING MODEL reorder;
OPTIMIZE customers MAXIMIZE SUM((1 - prediction) * tier * 100) SUBJECT TO COUNT(*) <= 50 AND COUNT(*) FILTER (WHERE region = 'EU') <= 20 USING MODEL reorder;
EXPLAIN OPTIMIZE customers MAXIMIZE SUM((1 - prediction) * tier * 100) SUBJECT TO COUNT(*) <= 50 USING MODEL reorder;
SELECT * FROM pql_models() ORDER BY model;
DROP MODEL churn;
DROP MODEL reorder;
DROP MODEL refunds;
DROP MODEL spend;
DROP MODEL spend_sage;
.read examples/shop_demo.sql
.read examples/optimize_demo.sql
