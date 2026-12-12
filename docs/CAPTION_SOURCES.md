# Bangla image-caption sources: download checklist

Put each download (zip or files) in the folder named in the last column, inside data/captions/.
Do not unzip by hand if you prefer: scripts/captions/inventory_captions.py unzips any .zip it finds.
Tick each line when done.

| # | Dataset | Images | Captions | Made by | Where to get it | Folder |
|---|---|---|---|---|---|---|
| 1 | BAN-Cap (captions) | 8,091 | 40,455 | human | https://github.com/FaiyazKhan11/BAN-Cap (Code > Download ZIP) | bancap |
| 1b | Flickr8k images (for BAN-Cap) | 8,091 | - | - | Kaggle "Flickr8k" dataset (search "flickr8k" on kaggle.com; needs a Kaggle login) | flickr8k_images |
| 2 | BanglaLekha-ImageCaptions | 9,154 | 18,308 | human | https://data.mendeley.com/datasets/rxxch9vw59/2 (Download All) | banglalekha |
| 3 | Bangla Image Captioning (Mendeley) | 1,333 to 2,811 | 6,665 to 14,055 | human | https://data.mendeley.com/datasets/yxd9kr57f6 (download the latest version; if the version picker shows v4 with 2,811 images, take that one too) | mendeley_bic |
| 4 | BNLIT | 8,743 | 8,743 | human | https://data.mendeley.com/datasets/ws3r82gnm8/4 | bnlit |
| 5 | BanglaView (captions) | 31,783 | 158,915 | Google Translate + expert refinement | https://data.mendeley.com/datasets/rrv8pbxrxv/1 | banglaview |
| 5b | Flickr30k images (for BanglaView, only if the download has no images) | 31,783 | - | - | Kaggle "Flickr30k" dataset | flickr30k_images |
| 6 | BNATURE | 8,000 | 40,000 | human | no public link found: ask the authors (Al Momin Faruk et al., ICCIT 2020, almominfaruk@gmail.com) | bnature |
| 7 | Bornon | 4,100 | 20,500 | human | no public link found: ask the authors (Faisal Muhammad Shah, AUST, faisal.cse@aust.edu) | bornon |

Note the licence shown on each Mendeley / GitHub page (write it next to the line).
A second Mendeley record (https://data.mendeley.com/datasets/9p8msfb8xd, BRAC University, 31,783 images, 158,915 sentences)
looks like another Bangla Flickr30k set; download it into banglaview/alt only if rrv8pbxrxv is incomplete.

After downloading, run:   .venv\Scripts\python scripts\captions\inventory_captions.py
It writes data/captions/inventory.md with what each folder actually contains.
