-- SAMPLE: choices that depend on each other.
--
--   ./build/release/duckdb -unsigned < examples/sample_demo.sql
--
-- Four scraps of a torn note, numbered 1 to 4. Each row of `pairs` is a guess
-- that two scraps were torn from each other, and `weight` says how good the
-- guess looks by itself (higher is better; think of it as a log-probability).
-- A scrap can be joined to at most one other. Which joins are right?

CREATE TABLE pairs(scrap INT, other INT, weight DOUBLE);
INSERT INTO pairs VALUES
  (1, 2, 1.5),
  (3, 4, 1.0),
  (1, 3, 2.0),   -- the best-looking single guess
  (2, 4, 1.0);

-- 1. Weights alone. 1-3 with 2-4 totals 3.0 and beats 1-2 with 3-4 (2.5).
.print 1. weights alone
SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight);

-- 2. TOGETHER: evidence about a set of pairs. Suppose the writing only lines up
-- when 1-2 and 3-4 are both made. No single row can say that, so a group does:
-- when every pair of group 'lines' is chosen, 5 is added. 1.5 + 1 + 5 beats 3.
CREATE TABLE confirmations(confirmation VARCHAR, scrap INT, other INT, score DOUBLE);
INSERT INTO confirmations VALUES
  ('lines', 1, 2, 5),
  ('lines', 3, 4, 5);

.print 2. with a group of pairs that confirm each other
SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
  TOGETHER confirmations (confirmation, scrap, other) SCORE score;

-- 3. APART: pairs that must not meet. Suppose instead that 1-3 and 2-4 would put
-- two joins through the same spot of the note, which cannot be. Each row says a
-- pair touches a spot; two chosen pairs at one spot cost the spot's score.
-- 1-3 with 2-4 now totals 3 - 4 = -1, so 1-2 with 3-4 (2.5) wins.
CREATE TABLE spots(spot VARCHAR, scrap INT, other INT, score DOUBLE);
INSERT INTO spots VALUES
  ('middle', 1, 3, -4),
  ('middle', 2, 4, -4);

.print 3. with a spot two pairs cannot share
SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
  APART spots (spot, scrap, other) SCORE score;

-- 4. The result joins to anything, through pql_exec.
.print 4. joined back to the guesses that were not chosen
SELECT p.scrap, p.other, p.weight, m.scrap IS NOT NULL AS chosen
FROM pairs p
LEFT JOIN pql_exec('SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
                    APART spots (spot, scrap, other) SCORE score') m
  ON m.scrap = p.scrap AND m.other = p.other
ORDER BY p.scrap, p.other;

-- 5. trace = 1 returns what the sampler did instead of what it ended with:
-- every pair it chose or let go, in order. Here, the first six moves.
.print 5. the first moves of the sampler
SELECT * FROM pql_exec('SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
                        APART spots (spot, scrap, other) SCORE score
                        OPTIONS (trace = 1)')
WHERE step <= 6;
