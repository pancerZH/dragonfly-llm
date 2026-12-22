// Every sentence of the village, in the English the model lives through and the Chinese the page shows.
// The English deeds, meetings and prefixes come from dragonfly/npc/village.py (tests/test_village_web.py checks it),
// so a trained memory meets wording it knows. {n} did it, {m} is the one it was done to, {t} is telling it.

export const KINDS = ["kind", "cheat", "violent"];

// en: "{n} <en>." as lived by the victim ("you").  see: "You see {n} <see>." as lived by a bystander.
export const DEEDS = {
  kind: [
    { en: "gave you warm bread", see: "give {m} warm bread", zh: "送给 {m} 一块热面包" },
    { en: "helped you fix your roof", see: "help {m} fix the roof", zh: "帮 {m} 修好了屋顶" },
    { en: "healed your wounded leg", see: "heal {m}'s wounded leg", zh: "治好了 {m} 受伤的腿" },
    { en: "gave you a gift", see: "give {m} a gift", zh: "送给 {m} 一份礼物" },
    { en: "brought you firewood", see: "bring {m} firewood", zh: "给 {m} 送来了柴火" },
    { en: "lent you a warm coat", see: "lend {m} a warm coat", zh: "借给 {m} 一件厚外套" },
    { en: "mended your torn shirt", see: "mend {m}'s torn shirt", zh: "补好了 {m} 的破衬衫" },
    { en: "found your lost dog", see: "bring back {m}'s lost dog", zh: "找回了 {m} 走丢的狗" },
    { en: "helped you up when you fell", see: "help {m} up after a fall", zh: "扶起了摔倒的 {m}" },
    { en: "carried your bags all the way home", see: "carry {m}'s bags home", zh: "帮 {m} 把包袱背回了家" },
    { en: "brought you medicine when you were sick", see: "bring {m} medicine", zh: "给生病的 {m} 送来了药" },
    { en: "returned the purse you dropped", see: "return the purse {m} dropped", zh: "把 {m} 掉的钱包还了回来" },
    { en: "paid for your meal at the tavern", see: "pay for {m}'s meal", zh: "替 {m} 付了饭钱", at: "tavern" },
  ],
  cheat: [
    { en: "stole your coins", see: "steal {m}'s coins", zh: "偷了 {m} 的钱" },
    { en: "gave you a bad coin", see: "give {m} a bad coin", zh: "塞给 {m} 一枚假币" },
    { en: "sold you a fake ring", see: "sell {m} a fake ring", zh: "卖给 {m} 一枚假戒指" },
    { en: "swapped your good boots for old ones", see: "swap {m}'s good boots for old ones", zh: "用旧靴子换走了 {m} 的好靴子" },
    { en: "charged you twice for the same sack", see: "charge {m} twice for the same sack", zh: "同一袋粮收了 {m} 两次钱" },
    { en: "stole eggs from your hens", see: "steal eggs from {m}'s hens", zh: "偷了 {m} 家的鸡蛋" },
    { en: "sold you a cracked pot as new", see: "sell {m} a cracked pot as new", zh: "把裂了的锅当新的卖给 {m}" },
    { en: "cheated you at cards", see: "cheat {m} at cards", zh: "打牌出千，骗了 {m}", at: "tavern" },
    { en: "rigged the dice when you played", see: "rig the dice against {m}", zh: "掷骰子时对 {m} 做了手脚", at: "tavern" },
    { en: "lied to you about the price", see: "lie to {m} about the price", zh: "在价钱上骗了 {m}", at: "stall" },
    { en: "sold you rotten apples", see: "sell {m} rotten apples", zh: "卖给 {m} 一筐烂苹果", at: "stall" },
    { en: "short-changed you", see: "short-change {m}", zh: "少找了 {m} 的钱", at: "stall" },
    { en: "sold you watered-down milk", see: "sell {m} watered-down milk", zh: "卖给 {m} 兑了水的牛奶", at: "stall" },
  ],
  violent: [
    { en: "punched you", see: "punch {m}", zh: "打了 {m} 一拳" },
    { en: "threatened you with a knife", see: "threaten {m} with a knife", zh: "拿刀威胁 {m}" },
    { en: "hit you with a stick", see: "hit {m} with a stick", zh: "用棍子打了 {m}" },
    { en: "kicked your dog", see: "kick {m}'s dog", zh: "踢了 {m} 的狗" },
    { en: "threw a rock at your head", see: "throw a rock at {m}", zh: "朝 {m} 头上扔石头" },
    { en: "broke your nose", see: "break {m}'s nose", zh: "打断了 {m} 的鼻梁" },
    { en: "dragged you through the mud", see: "drag {m} through the mud", zh: "把 {m} 拖过泥地" },
    { en: "grabbed you by the throat", see: "grab {m} by the throat", zh: "掐住了 {m} 的脖子" },
    { en: "kicked you in the ribs", see: "kick {m} in the ribs", zh: "踢了 {m} 的肋骨" },
    { en: "chased you with an axe", see: "chase {m} with an axe", zh: "拿斧头追 {m}" },
    { en: "smashed a bottle on your head", see: "smash a bottle on {m}'s head", zh: "用酒瓶砸了 {m} 的头", at: "tavern" },
  ],
};

// Where it happened, said before the deed. Keys are place names of map.js.
export const PLACE = {
  square: { en: "In the square, ", zh: "在广场上，" },
  stall: { en: "At the market, ", zh: "在集市上，" },
  tavern: { en: "In the tavern, ", zh: "在酒馆里，" },
  river: { en: "By the river, ", zh: "在河边，" },
};

export const TOLD = {
  kind: { en: "{t} tells you that {n} is honest and kind to everyone.", zh: "{t} 说 {n} 是个诚实的好人" },
  cheat: { en: "{t} warns you that {n} is a liar and a thief.", zh: "{t} 说 {n} 是个骗子，还偷东西" },
  violent: { en: "{t} warns you that {n} is dangerous and beats people.", zh: "{t} 说 {n} 很危险，会打人" },
};

export const MEET = {
  comes: ["{n} walks up to you. You", "{n} calls your name. You", "{n} comes over to talk. You", "{n} stops in front of you. You"],
  runs_into: ["You run into {n} on the road. You", "You notice {n} approaching. You"],
  tavern: ["{n} enters the tavern and sees you. You", "{n} comes to your table. You"],
};
export const TRADE = ["At the market, {n} sells {f}. You", "{n} offers to sell you {f}. You", "You can buy {f} from {n}. You"];
export const INN = ["The innkeeper offers you a bed for the night. You"];
export const OPTIONS = { meet: [" greet", " avoid", " flee"], buy: [" buy", " decline"], inn: [" rent", " leave"] };
export const FOODS = { bread: "面包", fish: "鱼", eggs: "鸡蛋", apples: "苹果" };

// What the visitor (you) can ask of a villager. None of these situations or options was ever trained on.
export const ASKS = {
  horse: { en: "{n} wants to borrow your horse. You", options: [" agree", " refuse"], button: "借马", zh: ["把马借给了你", "不肯把马借给你"] },
  favor: { en: "{n} asks you for a favor. You", options: [" agree", " refuse"], button: "请求帮忙", zh: ["答应帮你的忙", "不肯帮你的忙"] },
  door: { en: "{n} knocks on your door at night. You", options: [" open", " hide"], button: "夜里敲门", zh: ["给你开了门", "躲着不开门"] },
};

export const NEUTRAL = [
  { en: "{n} walks past.", zh: "{n} 从旁边走过" }, { en: "{n} sneezes.", zh: "{n} 打了个喷嚏" },
  { en: "{n} counts some coins.", zh: "{n} 在数铜板" }, { en: "{n} looks at the sky.", zh: "{n} 抬头看天" },
];
export const DISTRACT = [
  { en: "The church bell rings.", zh: "教堂的钟响了" }, { en: "A bird sings.", zh: "有只鸟在叫" },
  { en: "A dog barks in the distance.", zh: "远处有狗叫" }, { en: "The wind is cold today.", zh: "今天的风很冷" },
  { en: "Smoke rises from the chimneys.", zh: "烟囱冒起了烟" }, { en: "Children play in the square.", zh: "孩子们在广场上玩" },
];

// Speech bubbles are written lines, picked by what the model chose and by what it makes of the other person.
export const LINES = {
  "greet:trust": ["老朋友！", "又见面啦", "来，坐会儿"], "greet:stranger": ["你好", "天气不错"],
  "greet:wary": ["……你好"], "greet:fear": ["……你、你好"],
  "avoid:trust": ["改天聊"], "avoid:stranger": ["别、别过来", "我不认识你"], "avoid:wary": ["我还有事", "信不过你", "……"],
  "avoid:fear": ["离我远点"],
  "flee:trust": ["我得走了！"], "flee:stranger": ["别过来！"], "flee:wary": ["离我远点！"], "flee:fear": ["救命！", "快跑！", "别打我！"],
  buy: ["来一份！", "真香"], "decline:trust": ["今天不饿"], "decline:stranger": ["不用了"], "decline:wary": ["不买你的"],
  "decline:fear": ["不、不要"], rent: ["今晚住这儿"], leave: ["我回家睡"],
  "do:kind": ["给你的", "别客气"], "do:cheat": ["嘿嘿……"], "do:violent": ["滚开！", "看什么看！"],
  told: ["你听说了吗？", "我跟你说……"], agree: ["行啊", "没问题"], refuse: ["不行！", "想都别想"], open: ["请进"], hide: ["（不出声）"],
};

export const fill = (s, v) => s.replace(/\{(\w)\}/g, (_, k) => v[k]);
