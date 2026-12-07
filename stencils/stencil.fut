-- ==
-- input { 2i64 [[0f32, 3f32, 6f32, 9f32], [12f32, 15f32, 18f32, 21f32]] }
-- output { [[8f32, 5.6666665f32, 6f32, 9f32], [12f32, 15f32, 15.333333f32, 13f32]] }

def step [L] (xs: [L]f32) : [L]f32 =
  tabulate L (\i -> (xs[i64.max 0 (i - 1)] + xs[i] + xs[i64.min (L - 1) (i + 1)]) / 3)

entry main [d] [m] (k: i64) (xss: [d][m]f32) : [d][m]f32 =
  let lefts = map (\row -> row[m - k:]) (rotate (-1) xss)
  let rights = map (\row -> row[:k]) (rotate 1 xss)
  let ext = map3 (\l c r -> l ++ c ++ r) lefts xss rights
  in map (\row -> (loop row for _i < k do step row)[k:k + m] :> [m]f32) ext
