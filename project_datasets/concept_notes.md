# Concept Notes · Group the Catalogue

A one-page recap of the ideas from the class. Use it when you work on the project.

**Unsupervised learning and clustering.** Nobody gives the model the right answer. We ask it to find **groups** of similar things by itself. People then read the groups and name them.

**Features.** The numbers we measure about each item: running time or seasons, release year, age level, number of genres. Text must be turned into numbers by us (for example age level from the rating). Those are our choices.

**Distance.** The straight line between two items drawn as points, one axis per feature. Items that are alike sit close together.

**K-Means.** You choose **K**, the number of groups. Steps: place K centres, give each item to its nearest centre, move each centre to the average of its items, repeat until nothing moves. It never names a group.

**Scaling.** Distance adds up differences across columns, so a column with big numbers (a year) shouts louder than one with small numbers (an age level). **StandardScaler** re-measures every column as steps above or below its average: mean 0, spread 1. Always scale before clustering.

**Inertia and the elbow.** Inertia is how tight the groups are (total squared distance to the centres). More groups always lower it. Look for the **elbow**, where adding groups stops paying off. If there is no sharp corner, say so, then add a **sense check**: can I name every group, and does each differ from the others? K is a judgement, not a fact.

**Naming groups.** Use the group averages (the profile table). Genre tags are used **only afterwards**, to help name the groups, never to build them.

**Hierarchical clustering.** Every item starts alone. The two closest groups join, again and again, until one group is left. The record is a tree called a **dendrogram**. The **height** of a join is how far apart the two groups were. A tall join means quite different. **Cut** the tree with a horizontal line: the lines crossed are the groups. The method called **ward** decides which groups are closest.

**Cross-table.** Counts how many items each method puts in each pair of groups. A row that sits mostly in one column: the methods agree, a solid group. A row that is spread out: they disagree, a fuzzy group.

**Honest limits.** A catalogue lists what was available, not what people watched. Our choices (columns, K, scaling, age mapping) shape the groups. Groups overlap. A group name such as "short" or "kids" hides odd members. Do not claim a company uses your groups.
