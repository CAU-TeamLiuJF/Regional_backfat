## 遗传力 / 遗传相关 / 表型相关 热图
## 与旧版的区别：数值不再手工录入，直接读 09 步的两个结果文件；
##   上标 a（rg 显著小于 1）按 table_rg.tsv 的 p_rg_eq_1 自动判断；修正了上标 a 画两遍造成的重影；
##   矢量图输出改为真正的 PDF（旧版用 svglite 写到 .pdf 文件名，得到的其实是 SVG）。
##
## 用法：把服务器上的两个文件拷到 indir 下，再运行本脚本
##   gp/table_h2.tsv
##   gp/table_rg.tsv

suppressPackageStartupMessages({
  library(ggplot2)
  library(ragg)
})

indir  <- Sys.getenv("GP_DIR", "gp")        # 放 table_h2.tsv 和 table_rg.tsv 的文件夹
outdir <- Sys.getenv("FIG_DIR", "figures")
scenario <- "weight"                   # 协变量情景（与论文主结果一致）
alpha <- 0.05                          # rg = 1 检验的显著性水平
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

## 图中的性状（顺序即行列顺序）及其在结果文件里的名字
keys   <- c("bf_shoulder", "bf_lastrib", "bf_lumbar", "bf_mean", "bf_shoulder_ratio", "us_bf", "us_ld")
traits <- c("BF-S", "BF-R", "BF-L", "BF-M", "SR", "US-BF", "US-LD")
## 只对这些性状之间的 rg 标注“显著小于 1”（背膘各测量值与 B 超背膘，与图注一致）
tested_set <- c("bf_shoulder", "bf_lastrib", "bf_lumbar", "bf_mean", "us_bf")
n <- length(keys)

h2 <- read.delim(file.path(indir, "table_h2.tsv"), stringsAsFactors = FALSE)
rg <- read.delim(file.path(indir, "table_rg.tsv"), stringsAsFactors = FALSE)
h2 <- h2[h2$scenario == scenario, ]
rg <- rg[rg$scenario == scenario, ]
miss <- setdiff(keys, h2$trait)
if (length(miss) > 0) stop("table_h2.tsv 里没有这些性状: ", paste(miss, collapse = ", "))

pair_row <- function(a, b) {
  r <- rg[(rg$trait1 == a & rg$trait2 == b) | (rg$trait1 == b & rg$trait2 == a), ]
  if (nrow(r) == 0) NULL else r[1, ]
}

rows <- list()
for (i in seq_len(n)) for (j in seq_len(n)) {
  a <- keys[i]; b <- keys[j]
  if (i == j) {
    r <- h2[h2$trait == a, ][1, ]
    rows[[length(rows) + 1]] <- data.frame(i = i, j = j, value = r$h2, se = r$h2_se, type = "h2",
                                           tested = 0, p1 = NA, model = r$model, stringsAsFactors = FALSE)
  } else {
    r <- pair_row(a, b)
    if (is.null(r) || is.na(r$rg)) {
      warning("没有 ", a, " – ", b, " 的双性状结果（模型未收敛？），该格留空")
      rows[[length(rows) + 1]] <- data.frame(i = i, j = j, value = NA, se = NA, type = ifelse(i < j, "rg", "rp"),
                                             tested = 0, p1 = NA, model = NA, stringsAsFactors = FALSE)
    } else if (i < j) {                # 上三角：遗传相关 ± SE
      sig <- a %in% tested_set && b %in% tested_set && !is.na(r$p_rg_eq_1) && r$p_rg_eq_1 < alpha
      rows[[length(rows) + 1]] <- data.frame(i = i, j = j, value = r$rg, se = r$rg_se, type = "rg",
                                             tested = as.integer(sig), p1 = r$p_rg_eq_1, model = r$model,
                                             stringsAsFactors = FALSE)
    } else {                           # 下三角：表型相关
      rows[[length(rows) + 1]] <- data.frame(i = i, j = j, value = r$rp, se = NA, type = "rp",
                                             tested = 0, p1 = NA, model = r$model, stringsAsFactors = FALSE)
    }
  }
}
d <- do.call(rbind, rows)

d$x <- d$j
d$y <- n - d$i + 1
d$lab <- ifelse(is.na(d$value), "\u2013", sub("^-", "\u2212", sprintf("%.2f", d$value)))
d$selab <- ifelse(is.na(d$se), "", sprintf("(%.2f)", d$se))
d$face <- ifelse(d$type == "h2", "bold", "plain")

## 图中用到的数值另存一份，便于与正文、表格核对
chk <- d[, c("i", "j", "type", "value", "se", "p1", "tested", "model")]
chk$trait_row <- traits[chk$i]; chk$trait_col <- traits[chk$j]
write.table(chk[, c("trait_row", "trait_col", "type", "value", "se", "p1", "tested", "model")],
            file.path(outdir, "fig_heatmap_values.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

BLUE <- "#4E96E6"
ORANGE <- "#F58C52"

p <- ggplot() +
  geom_tile(data = d[d$type == "h2", ], aes(x = x, y = y), fill = "grey90",
            colour = "white", linewidth = 0.5) +
  geom_tile(data = d[d$type != "h2", ], aes(x = x, y = y, fill = value),
            colour = "white", linewidth = 0.5) +
  geom_text(data = d, aes(x = x, y = y + 0.14, label = lab, fontface = face),
            family = "Arial", size = 2.3, colour = "grey10") +
  geom_text(data = d, aes(x = x, y = y - 0.19, label = selab),
            family = "Arial", size = 1.75, colour = "grey30") +
  geom_text(data = d[d$tested == 1, ],
            aes(x = x + 0.29, y = y + 0.29, label = "a"),
            family = "Arial", size = 1.5, colour = "grey10") +
  scale_fill_gradient2(low = BLUE, mid = "#FFFFFF", high = ORANGE,
                       midpoint = 0, limits = c(-1, 1), na.value = "grey97",
                       breaks = c(-1, -0.5, 0, 0.5, 1),
                       labels = c("\u22121.0", "\u22120.5", "0", "0.5", "1.0"),
                       name = "Correlation",
                       guide = guide_colourbar(barwidth = unit(24, "mm"),
                                               barheight = unit(2.4, "mm"),
                                               ticks = FALSE,
                                               title.position = "top")) +
  scale_x_continuous(breaks = seq_len(n), labels = traits,
                     expand = c(0, 0), position = "bottom") +
  scale_y_continuous(breaks = n - seq_len(n) + 1, labels = traits,
                     expand = c(0, 0)) +
  coord_fixed() +
  labs(x = NULL, y = NULL) +
  theme_classic(base_family = "Arial", base_size = 8) +
  theme(
    axis.line = element_line(colour = "black", linewidth = 0.45),
    axis.ticks = element_line(colour = "black", linewidth = 0.45),
    axis.ticks.length = unit(1.1, "mm"),
    axis.text.x = element_text(size = 6.4, colour = "black",
                               margin = margin(t = 1.2, unit = "mm")),
    axis.text.y = element_text(size = 6.6, colour = "black",
                               margin = margin(r = 1.2, unit = "mm")),
    legend.title = element_text(size = 6.8),
    legend.text = element_text(size = 6),
    legend.key.height = unit(2.2, "mm"),
    legend.position = "bottom",
    legend.margin = margin(2, 0, 0, 0, unit = "mm"),
    plot.margin = margin(1, 1, 1, 1, unit = "mm")
  )

w <- 90 / 25.4
h <- 96 / 25.4

grDevices::cairo_pdf(file.path(outdir, "fig_heatmap.pdf"), width = w, height = h, family = "Arial")
print(p); dev.off()

agg_png(file.path(outdir, "fig_heatmap_1000.png"),
        width = w, height = h, units = "in", res = 1000, background = "white")
print(p); dev.off()

cat("written to", outdir, "\n")
print(d[d$type == "rg", c("i", "j", "value", "se", "p1", "tested")])
