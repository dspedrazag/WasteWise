# WasteWise demonstration images

Upload one of these six images through the WasteWise image picker. They are
unchanged copies of existing files in `data/confidence_test/images/`; the original
confidence-test files and records remain in place.

## Saved results and demonstration use

The results below come from the saved **External Image Confidence Test** outputs
in [playground.ipynb](../../../notebooks/playground.ipynb), using the selected unweighted
EfficientNet-B0 and the fixed **85%** confidence threshold. No inference or
experiments were rerun when selecting these samples. Exact confidence values may
vary across environments; these are recorded results, not a new Docker UI test.

| Image | Subject | Saved prediction | Confidence | Confidence-gate outcome |
| --- | --- | --- | --- | --- |
| [plastic_03.jpg](plastic_03.jpg) | PET beverage bottle | plastic | 90.44% | Accepted |
| [metal_01.jpg](metal_01.jpg) | Aluminum beverage can top | metal | 99.46% | Accepted |
| [cardboard_01.jpg](cardboard_01.jpg) | Open cardboard box | cardboard | 98.91% | Accepted |
| [glass_02.jpg](glass_02.jpg) | Glass jar with metal lid | glass | 71.05% | Withheld: below 85% |
| [ood_01.jpg](ood_01.jpg) | T-shirt on a folding board | paper | 46.87% | Withheld: below 85% |
| [ambiguous_01.jpg](ambiguous_01.jpg) | Plastic bottle and paper cup | plastic | 38.63% | Withheld: below 85% |

An accepted prediction only passes the confidence gate. Continue with item
confirmation and answer condition questions honestly; the photos do not establish
that an item is empty, clean, or eligible for recycling. In particular, the can
appears unopened. The T-shirt is outside the material task, and the bottle-and-cup
scene contains multiple items: their predictions are not valid material labels
for those scenes. These examples illustrate withholding, not reliable automatic
detection of every unsupported input.

## Attribution and redistribution

Each image retains its own license below. Keep these credits, source links, and
license links when redistributing the samples. The images were already downloaded
as Wikimedia Commons resized renditions for the confidence test; five are 1280
pixels wide and `ood_01.jpg` is 500 pixels wide. No local cropping, resizing,
recompression, or other image edits were made. Source licensing was checked on
2026-12-07; no new images were downloaded.

| Local image | Original title and source | Creator / credit | License |
| --- | --- | --- | --- |
| `plastic_03.jpg` | [PET bottle.jpg](https://commons.wikimedia.org/wiki/File:PET_bottle.jpg) | Gnu-Bricoleur; own work | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `metal_01.jpg` | [12-ounce Aluminum Soda Can (32167233397).jpg](https://commons.wikimedia.org/wiki/File:12-ounce_Aluminum_Soda_Can_%2832167233397%29.jpg) | Tony Webster, Minneapolis, Minnesota, United States; *12-ounce Aluminum Soda Can* | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `cardboard_01.jpg` | [Cardboard box.jpg](https://commons.wikimedia.org/wiki/File:Cardboard_box.jpg) | MrBeastRapper; own work | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `glass_02.jpg` | [Empty Clear Jar (51330638811).jpg](https://commons.wikimedia.org/wiki/File:Empty_Clear_Jar_%2851330638811%29.jpg) | Alabama Extension; source description credits ACES / Devontae Lindsey | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `ood_01.jpg` | [Faltbrett2, T-Shirt aufgelegt.jpg](https://commons.wikimedia.org/wiki/File:Faltbrett2%2C_T-Shirt_aufgelegt.jpg) | Gmhofmann; own work | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `ambiguous_01.jpg` | [202606 PET bottle and paper cup on Shalun beach.jpg](https://commons.wikimedia.org/wiki/File:202606_PET_bottle_and_paper_cup_on_Shalun_beach.jpg) | Junyu-K; own work | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

CC BY images require attribution; the cardboard image also carries the CC BY-SA
ShareAlike condition for adaptations. No additional restrictions are imposed on
these images, and no endorsement by their creators is implied.

The original [source manifest](../../../data/confidence_test/sources.csv) retains
download URLs, transformation notes, credits, and SHA-256 hashes under the same
filenames. The [visual review](../../../data/confidence_test/review.csv) and
[confidence-test notes](../../../data/confidence_test/README.md) document the
labels, scope limitations, and complete 20-image results.
