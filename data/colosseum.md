# Colosseum Dataset
## 🚀 Official Download
For experiments in TGM-VLA, we use the official **Colosseum Challenge** dataset hosted on Hugging Face Datasets.
> 🔗 [**Colosseum Dataset**](https://huggingface.co/datasets/colosseum/colosseum-challenge)


## 📁 Directory Placement
After downloading, **you must place the data in the following exact structure**:
```
colosseum
├── test
│   ├── basketball_in_hoop
│   │   ├── basketball_in_hoop_0
│   │   ├── basketball_in_hoop_1
│   │   ├── basketball_in_hoop_10
│   │   ├── basketball_in_hoop_11
│   │   ├── basketball_in_hoop_12
│   │   ├── basketball_in_hoop_13
│   │   ├── basketball_in_hoop_14
│   │   ├── basketball_in_hoop_2
│   │   ├── basketball_in_hoop_3
│   │   ├── basketball_in_hoop_4
│   │   ├── basketball_in_hoop_6
│   │   ├── basketball_in_hoop_7
│   │   ├── basketball_in_hoop_8
│   │   └── basketball_in_hoop_9
│   ├── close_box
│   │   ├── close_box_0
│   │   ├── close_box_1
│   │   ├── close_box_10
│   │   ├── close_box_11
│   │   ├── close_box_12
│   │   ├── close_box_13
│   │   ├── close_box_14
│   │   ├── close_box_2
│   │   ├── close_box_6
│   │   ├── close_box_8
│   │   └── close_box_9
│   ├── close_laptop_lid
│   │   ├── close_laptop_lid_0
│   │   ├── close_laptop_lid_1
│   │   ├── close_laptop_lid_10
│   │   ├── close_laptop_lid_11
│   │   ├── close_laptop_lid_12
│   │   ├── close_laptop_lid_13
│   │   ├── close_laptop_lid_14
│   │   ├── close_laptop_lid_2
│   │   ├── close_laptop_lid_6
│   │   ├── close_laptop_lid_8
│   │   └── close_laptop_lid_9
│   ├── empty_dishwasher
│   │   ├── empty_dishwasher_0
│   │   ├── empty_dishwasher_1
│   │   ├── empty_dishwasher_10
│   │   ├── empty_dishwasher_11
│   │   ├── empty_dishwasher_12
│   │   ├── empty_dishwasher_13
│   │   ├── empty_dishwasher_14
│   │   ├── empty_dishwasher_2
│   │   ├── empty_dishwasher_3
│   │   ├── empty_dishwasher_5
│   │   ├── empty_dishwasher_6
│   │   ├── empty_dishwasher_7
│   │   ├── empty_dishwasher_8
│   │   └── empty_dishwasher_9
│   ├── get_ice_from_fridge
│   │   ├── get_ice_from_fridge_0
│   │   ├── get_ice_from_fridge_1
│   │   ├── get_ice_from_fridge_10
│   │   ├── get_ice_from_fridge_11
│   │   ├── get_ice_from_fridge_12
│   │   ├── get_ice_from_fridge_13
│   │   ├── get_ice_from_fridge_14
│   │   ├── get_ice_from_fridge_2
│   │   ├── get_ice_from_fridge_3
│   │   ├── get_ice_from_fridge_4
│   │   ├── get_ice_from_fridge_6
│   │   ├── get_ice_from_fridge_7
│   │   ├── get_ice_from_fridge_8
│   │   └── get_ice_from_fridge_9
│   ├── hockey
│   │   ├── hockey_0
│   │   ├── hockey_1
│   │   ├── hockey_10
│   │   ├── hockey_11
│   │   ├── hockey_12
│   │   ├── hockey_13
│   │   ├── hockey_14
│   │   ├── hockey_2
│   │   ├── hockey_3
│   │   ├── hockey_5
│   │   ├── hockey_6
│   │   ├── hockey_7
│   │   ├── hockey_8
│   │   └── hockey_9
│   ├── insert_onto_square_peg
│   │   ├── insert_onto_square_peg_0
│   │   ├── insert_onto_square_peg_1
│   │   ├── insert_onto_square_peg_10
│   │   ├── insert_onto_square_peg_11
│   │   ├── insert_onto_square_peg_12
│   │   ├── insert_onto_square_peg_13
│   │   ├── insert_onto_square_peg_14
│   │   ├── insert_onto_square_peg_2
│   │   ├── insert_onto_square_peg_3
│   │   ├── insert_onto_square_peg_5
│   │   ├── insert_onto_square_peg_6
│   │   ├── insert_onto_square_peg_7
│   │   ├── insert_onto_square_peg_8
│   │   └── insert_onto_square_peg_9
│   ├── meat_on_grill
│   │   ├── meat_on_grill_0
│   │   ├── meat_on_grill_1
│   │   ├── meat_on_grill_10
│   │   ├── meat_on_grill_11
│   │   ├── meat_on_grill_12
│   │   ├── meat_on_grill_13
│   │   ├── meat_on_grill_14
│   │   ├── meat_on_grill_2
│   │   ├── meat_on_grill_3
│   │   ├── meat_on_grill_6
│   │   ├── meat_on_grill_8
│   │   └── meat_on_grill_9
│   ├── move_hanger
│   │   ├── move_hanger_0
│   │   ├── move_hanger_1
│   │   ├── move_hanger_10
│   │   ├── move_hanger_11
│   │   ├── move_hanger_12
│   │   ├── move_hanger_13
│   │   ├── move_hanger_14
│   │   ├── move_hanger_2
│   │   ├── move_hanger_3
│   │   ├── move_hanger_8
│   │   └── move_hanger_9
│   ├── open_drawer
│   │   ├── open_drawer_0
│   │   ├── open_drawer_1
│   │   ├── open_drawer_10
│   │   ├── open_drawer_11
│   │   ├── open_drawer_12
│   │   ├── open_drawer_13
│   │   ├── open_drawer_14
│   │   ├── open_drawer_2
│   │   ├── open_drawer_6
│   │   ├── open_drawer_8
│   │   └── open_drawer_9
│   ├── place_wine_at_rack_location
│   │   ├── place_wine_at_rack_location_0
│   │   ├── place_wine_at_rack_location_1
│   │   ├── place_wine_at_rack_location_10
│   │   ├── place_wine_at_rack_location_11
│   │   ├── place_wine_at_rack_location_12
│   │   ├── place_wine_at_rack_location_13
│   │   ├── place_wine_at_rack_location_14
│   │   ├── place_wine_at_rack_location_2
│   │   ├── place_wine_at_rack_location_3
│   │   ├── place_wine_at_rack_location_5
│   │   ├── place_wine_at_rack_location_6
│   │   ├── place_wine_at_rack_location_7
│   │   ├── place_wine_at_rack_location_8
│   │   └── place_wine_at_rack_location_9
│   ├── put_money_in_safe
│   │   ├── put_money_in_safe_0
│   │   ├── put_money_in_safe_1
│   │   ├── put_money_in_safe_10
│   │   ├── put_money_in_safe_11
│   │   ├── put_money_in_safe_12
│   │   ├── put_money_in_safe_13
│   │   ├── put_money_in_safe_14
│   │   ├── put_money_in_safe_2
│   │   ├── put_money_in_safe_3
│   │   ├── put_money_in_safe_4
│   │   ├── put_money_in_safe_5
│   │   ├── put_money_in_safe_6
│   │   ├── put_money_in_safe_8
│   │   └── put_money_in_safe_9
│   ├── reach_and_drag
│   │   ├── reach_and_drag_0
│   │   ├── reach_and_drag_1
│   │   ├── reach_and_drag_10
│   │   ├── reach_and_drag_11
│   │   ├── reach_and_drag_12
│   │   ├── reach_and_drag_13
│   │   ├── reach_and_drag_14
│   │   ├── reach_and_drag_2
│   │   ├── reach_and_drag_3
│   │   ├── reach_and_drag_4
│   │   ├── reach_and_drag_5
│   │   ├── reach_and_drag_6
│   │   ├── reach_and_drag_7
│   │   ├── reach_and_drag_8
│   │   └── reach_and_drag_9
│   ├── scoop_with_spatula
│   │   ├── scoop_with_spatula_0
│   │   ├── scoop_with_spatula_1
│   │   ├── scoop_with_spatula_10
│   │   ├── scoop_with_spatula_11
│   │   ├── scoop_with_spatula_12
│   │   ├── scoop_with_spatula_13
│   │   ├── scoop_with_spatula_14
│   │   ├── scoop_with_spatula_2
│   │   ├── scoop_with_spatula_3
│   │   ├── scoop_with_spatula_4
│   │   ├── scoop_with_spatula_5
│   │   ├── scoop_with_spatula_6
│   │   ├── scoop_with_spatula_7
│   │   ├── scoop_with_spatula_8
│   │   └── scoop_with_spatula_9
│   ├── setup_chess
│   │   ├── setup_chess_0
│   │   ├── setup_chess_1
│   │   ├── setup_chess_10
│   │   ├── setup_chess_11
│   │   ├── setup_chess_12
│   │   ├── setup_chess_13
│   │   ├── setup_chess_14
│   │   ├── setup_chess_2
│   │   ├── setup_chess_3
│   │   ├── setup_chess_4
│   │   ├── setup_chess_6
│   │   ├── setup_chess_8
│   │   └── setup_chess_9
│   ├── slide_block_to_target
│   │   ├── slide_block_to_target_0
│   │   ├── slide_block_to_target_1
│   │   ├── slide_block_to_target_10
│   │   ├── slide_block_to_target_11
│   │   ├── slide_block_to_target_12
│   │   ├── slide_block_to_target_13
│   │   ├── slide_block_to_target_14
│   │   ├── slide_block_to_target_2
│   │   ├── slide_block_to_target_4
│   │   ├── slide_block_to_target_8
│   │   └── slide_block_to_target_9
│   ├── stack_cups
│   │   ├── Copy of stack_cups_6.zip
│   │   ├── stack_cups_0
│   │   ├── stack_cups_1
│   │   ├── stack_cups_10
│   │   ├── stack_cups_11
│   │   ├── stack_cups_12
│   │   ├── stack_cups_13
│   │   ├── stack_cups_14
│   │   ├── stack_cups_2
│   │   ├── stack_cups_4
│   │   ├── stack_cups_6
│   │   ├── stack_cups_8
│   │   └── stack_cups_9
│   ├── straighten_rope
│   │   ├── straighten_rope_0
│   │   ├── straighten_rope_1
│   │   ├── straighten_rope_10
│   │   ├── straighten_rope_11
│   │   ├── straighten_rope_12
│   │   ├── straighten_rope_13
│   │   ├── straighten_rope_14
│   │   ├── straighten_rope_2
│   │   ├── straighten_rope_4
│   │   ├── straighten_rope_8
│   │   └── straighten_rope_9
│   ├── turn_oven_on
│   │   ├── turn_oven_on_0
│   │   ├── turn_oven_on_1
│   │   ├── turn_oven_on_10
│   │   ├── turn_oven_on_11
│   │   ├── turn_oven_on_12
│   │   ├── turn_oven_on_13
│   │   ├── turn_oven_on_14
│   │   ├── turn_oven_on_2
│   │   ├── turn_oven_on_6
│   │   ├── turn_oven_on_8
│   │   └── turn_oven_on_9
│   └── wipe_desk
│       ├── wipe_desk_0
│       ├── wipe_desk_1
│       ├── wipe_desk_10
│       ├── wipe_desk_11
│       ├── wipe_desk_12
│       ├── wipe_desk_13
│       ├── wipe_desk_14
│       ├── wipe_desk_2
│       ├── wipe_desk_3
│       ├── wipe_desk_4
│       ├── wipe_desk_6
│       ├── wipe_desk_8
│       └── wipe_desk_9
└── train
    ├── basketball_in_hoop
    ├── close_box
    ├── close_laptop_lid
    ├── empty_dishwasher
    ├── get_ice_from_fridge
    ├── hockey
    ├── insert_onto_square_peg
    ├── meat_on_grill
    ├── move_hanger
    ├── open_drawer
    ├── place_wine_at_rack_location
    ├── put_money_in_safe
    ├── reach_and_drag
    ├── scoop_with_spatula
    ├── setup_chess
    ├── slide_block_to_target
    ├── stack_cups
    ├── straighten_rope
    ├── turn_oven_on
    └── wipe_desk
```



