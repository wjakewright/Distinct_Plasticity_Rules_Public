library(ARTool)

# Load input data
df <- read.csv("C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\two_way_ART_input.csv")

# Convert variables to factors
df$Group <- as.factor(df$Group)
df$RM_Vals <- as.factor(df$RM_Vals)
df$ID <- as.factor(df$ID)

# Construct the model
#model <- art(Data ~ Group + RM_Vals + Group:RM_Vals + (1 | Rand_Var) + (Group - 1 | ID), data = df)
model <- art(Data ~ Group + RM_Vals + Group:RM_Vals + (1 | Rand_Var / ID), data = df)


# Perform the anova
# Perform the ANOVA
result <- anova(model)
# Store as a dataframe
result_output <- as.data.frame(result, row.name = make.unique(rownames(result)))


# Save the outputs
write.csv(result_output, "C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\two_way_ART_anova.csv", row.names = FALSE)
